# -*- coding: utf-8 -*-
"""俯視圖：把 cuVSLAM 的 3D 特徵點 (landmarks) 投影到 XY 平面，畫成 2D 地圖。

座標是 SLAM 的 world：原點 = cuVSLAM 啟動時的車子位置，右 = +X、上 = +Y，單位公尺。
滾輪縮放、左鍵拖曳平移、雙擊恢復自動顯示全圖。

同時畫兩條軌跡比對 SLAM 準不準：
  粉紅線 + 紅色車子 = cuVSLAM 估算的位置 (POSE_TOPIC)
  藍線 + 深藍車子   = 真實位置 (/odom，模擬器給的 ground truth)
/odom 的原點是模擬世界原點，跟 SLAM 不同；cuVSLAM 送出第一筆位置時，用同一時間的 odom 對齊兩個座標系。
"""

import collections
import math
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

from .robot_config import MotionEstimator, draw_robot

LANDMARKS_TOPIC = "/visual_slam/vis/landmarks_cloud"
POSE_TOPIC = "/visual_slam/vis/slam_odometry"

CELL = 0.05            # m，2D 地圖的格子大小
DEFAULT_HEIGHT = (0.15, 1.20)   # m，設定視窗裡高度篩選的預設值 (預設不篩選，勾選才生效)
HEIGHT_LIMITS = (-5.0, 10.0)    # m，高度可設定的範圍
PATH_STEP = 0.05       # m，移動超過此距離才記錄一個軌跡點
MIN_SCALE, MAX_SCALE, DEFAULT_SCALE = 2.0, 400.0, 40.0   # px/m
GRID_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)

# 車子圖案共用 robot_config.draw_robot (尺寸來自 robot_config.yaml)；這裡只決定軌跡線與機身顏色
SLAM_STYLE = {"path": "#ff4fa3", "robot": "#e01010", "name": "cuVSLAM"}
TRUTH_STYLE = {"path": "#1e88ff", "robot": "#0a2470", "name": "odom"}


class SlamView(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.scale = DEFAULT_SCALE
        self.center = (0.0, 0.0)   # 畫面中心的 SLAM 座標
        self.auto_fit = True
        self.drag_pos = None
        self.height_range = None   # None = 不依高度篩選；(zmin, zmax) = 只畫這個高度範圍的點
        self.show_slam = True      # 畫 cuVSLAM 軌跡與車子
        self.show_truth = True     # 畫 /odom 真實軌跡與車子
        self.slam_motion = MotionEstimator()    # 前進/後退 (控制車燈)
        self.truth_motion = MotionEstimator()
        self.clearMap()

    # ---------------- 資料 ----------------
    def clearMap(self):
        self.points = np.empty((0, 3))     # 最近一次收到的整張地圖 (未篩選)，改篩選條件時用來重畫
        self.shown_count = 0               # 篩選後實際畫出的點數
        self.cells = np.empty((0, 2))      # 有特徵點的格子中心 (x, y)
        self.path = []
        self.pose = None           # (x, y, yaw)
        self.stamp = None
        self.clearTruth()

    def clearTruth(self):
        self.truth_path = []               # odom 座標
        self.truth_pose = None             # (x, y, yaw)，odom 座標
        self.truth_stamp = None
        self.truth_history = collections.deque(maxlen=400)   # (stamp, x, y, yaw)，對齊時找同一時間的 odom
        self.anchor = None                 # odom -> SLAM 的 2D 轉換 (cos, sin, tx, ty)；None = 還沒對齊
        self.update()

    def setPoints(self, xyz):
        """xyz: N x 3，SLAM world 座標。cuVSLAM 每次都送整張地圖，所以直接取代舊的。"""
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        self.points = xyz[np.isfinite(xyz).all(axis=1) & (np.abs(xyz) < 10000).all(axis=1)]
        self.rebuildCells()

    def setHeightRange(self, height_range):
        """height_range: None = 顯示全部；(zmin, zmax) = 只畫這個高度 (m) 的點，立即重畫。

        注意 SLAM 的高度與傾斜若飄移，篩選結果會跟著偏。
        """
        self.height_range = height_range
        self.rebuildCells()

    def rebuildCells(self):
        xyz = self.points
        if self.height_range is not None:
            zmin, zmax = self.height_range
            xyz = xyz[(xyz[:, 2] >= zmin) & (xyz[:, 2] <= zmax)]
        self.shown_count = len(xyz)
        self.cells = (np.unique(np.floor(xyz[:, :2] / CELL), axis=0) + 0.5) * CELL
        self.update()

    def setPose(self, x, y, yaw, stamp):
        if self.pose is not None:
            # 模擬重播 (時間倒退) 或 cuVSLAM 重開 (突然跳回原點)：舊地圖的座標已失效
            restarted = math.hypot(x, y) < 0.2 and math.hypot(x - self.pose[0], y - self.pose[1]) > 1.0
            if stamp < self.stamp - 1.0 or restarted:
                self.clearMap()
        self.pose, self.stamp = (x, y, yaw), stamp
        self.slam_motion.update(x, y, yaw, stamp)
        if self.anchor is None:
            self.alignTruth()
        if not self.path or math.hypot(x - self.path[-1][0], y - self.path[-1][1]) > PATH_STEP:
            self.path.append((x, y))
        self.update()

    def setTruthPose(self, x, y, yaw, stamp):
        """真實位置 (/odom，odom 座標)，yaw 逆時針為正 (rad)。"""
        if self.truth_stamp is not None and stamp < self.truth_stamp - 1.0:
            self.clearTruth()      # 模擬重播：時間倒退
        self.truth_pose, self.truth_stamp = (x, y, yaw), stamp
        self.truth_motion.update(x, y, yaw, stamp)
        self.truth_history.append((stamp, x, y, yaw))
        if self.anchor is None and self.pose is not None:
            self.alignTruth()
        p = self.truth_path
        if not p or math.hypot(x - p[-1][0], y - p[-1][1]) > PATH_STEP:
            p.append((x, y))
        self.update()

    def alignTruth(self):
        """用時間最接近 SLAM 目前位置的 odom，算出 odom -> SLAM 的轉換 (平移 + 旋轉)。"""
        if self.pose is None or not self.truth_history:
            return
        ts, ox, oy, oyaw = min(self.truth_history, key=lambda h: abs(h[0] - self.stamp))
        if abs(ts - self.stamp) > 0.5:
            return                 # 時間對不上 (例如 odom 還沒送到這個時間)，等下一筆
        sx, sy, syaw = self.pose
        d = syaw - oyaw
        c, s = math.cos(d), math.sin(d)
        self.anchor = (c, s, sx - (c * ox - s * oy), sy - (s * ox + c * oy))

    def truthToSlam(self, points):
        """odom 座標的點 (N x 2) 轉成 SLAM 座標；還沒對齊時直接用 odom 座標。"""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.anchor is None:
            return points
        c, s, tx, ty = self.anchor
        return np.column_stack((c * points[:, 0] - s * points[:, 1] + tx, s * points[:, 0] + c * points[:, 1] + ty))

    def truthPoseInSlam(self):
        if self.truth_pose is None:
            return None
        x, y, yaw = self.truth_pose
        (px, py), = self.truthToSlam([(x, y)])
        if self.anchor is not None:
            yaw += math.atan2(self.anchor[1], self.anchor[0])
        return px, py, yaw

    def setTrajectoryVisible(self, slam, truth):
        self.show_slam, self.show_truth = slam, truth
        self.update()

    # ---------------- 視角 ----------------
    def zoom(self, factor):
        self.auto_fit = False
        self.scale = min(MAX_SCALE, max(MIN_SCALE, self.scale * factor))
        self.update()

    def centerRobot(self):
        pose = self.pose if self.pose is not None and self.show_slam else self.truthPoseInSlam()
        if pose is not None:
            self.auto_fit = False
            self.center = tuple(pose[:2])
            self.update()

    def fitAll(self, points):
        """顯示全部的點；忽略最外側 1%，避免少數錯誤的遠點把地圖縮得太小。"""
        low, high = np.zeros(2), np.zeros(2)
        if len(points):
            low, high = np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)
        paths = []
        if self.show_slam and self.pose is not None:
            paths.append(np.array(self.path + [self.pose[:2]]))
        if self.show_truth and self.truth_pose is not None:
            paths.append(self.truthToSlam(self.truth_path + [self.truth_pose[:2]]))
        for path in paths:
            low, high = np.minimum(low, path.min(axis=0)), np.maximum(high, path.max(axis=0))
        span = np.maximum(high - low, 4.0) * 1.1
        self.center = tuple((low + high) / 2)
        self.scale = min(MAX_SCALE, max(MIN_SCALE, min(self.width() / span[0], self.height() / span[1])))

    def wheelEvent(self, event):
        self.zoom(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_pos = event.pos()
        event.accept()

    def mouseMoveEvent(self, event):
        if self.drag_pos is not None:
            delta = event.pos() - self.drag_pos
            self.drag_pos = event.pos()
            self.auto_fit = False
            self.center = (self.center[0] - delta.x() / self.scale, self.center[1] + delta.y() / self.scale)
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        self.drag_pos = None
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.auto_fit = True
        self.update()
        event.accept()

    # ---------------- 繪圖 ----------------
    def toPixel(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.column_stack((self.width() / 2 + (points[:, 0] - self.center[0]) * self.scale,
                                self.height() / 2 - (points[:, 1] - self.center[1]) * self.scale))

    def drawCells(self, image, points, color):
        w, h = image.shape[1], image.shape[0]
        size = max(2, int(round(CELL * self.scale)))
        corner = np.floor(self.toPixel(points) - size / 2).astype(int)
        corner = corner[(corner > -size).all(axis=1) & (corner[:, 0] < w) & (corner[:, 1] < h)]
        for dy in range(size):
            for dx in range(size):
                x, y = corner[:, 0] + dx, corner[:, 1] + dy
                ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                image[y[ok], x[ok]] = color

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        if self.auto_fit:
            self.fitAll(self.cells)

        # 用 numpy 畫點，點數多時才不會拖慢畫面 (格式 0xffRRGGBB)
        image = np.full((h, w), 0xffffffff, np.uint32)
        self.drawCells(image, self.cells, 0xff0b3c5d)

        painter = QtGui.QPainter(self)
        painter.drawImage(0, 0, QtGui.QImage(image.data, w, h, w * 4, QtGui.QImage.Format_RGB32))
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # 格線
        step = next((s for s in GRID_STEPS if s * self.scale >= 40), GRID_STEPS[-1])
        painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 30), 1))
        x0, y0 = self.center[0] - w / 2 / self.scale, self.center[1] - h / 2 / self.scale
        for i in range(math.ceil(x0 / step), math.floor((x0 + w / self.scale) / step) + 1):
            x = (i * step - x0) * self.scale
            painter.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        for i in range(math.ceil(y0 / step), math.floor((y0 + h / self.scale) / step) + 1):
            y = h - (i * step - y0) * self.scale
            painter.drawLine(QtCore.QPointF(0, y), QtCore.QPointF(w, y))

        # 軌跡與車子：先畫真實 (藍)，再畫 cuVSLAM (粉紅/紅) 疊在上面
        truth = self.truthPoseInSlam()
        if self.show_truth and truth is not None:
            self.drawTrajectory(painter, self.truthToSlam(self.truth_path + [self.truth_pose[:2]]), truth, TRUTH_STYLE,
                                self.truth_motion.motion)
        if self.show_slam and self.pose is not None:
            self.drawTrajectory(painter, self.path + [self.pose[:2]], self.pose, SLAM_STYLE, self.slam_motion.motion)
        self.drawLegend(painter, h)

        # 文字
        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#333333"))
        height = "" if self.height_range is None else f"  (z {self.height_range[0]:.2f} ~ {self.height_range[1]:.2f} m)"
        if self.pose is not None and truth is not None and self.anchor is not None:
            err = math.hypot(self.pose[0] - truth[0], self.pose[1] - truth[1])
            yaw_err = math.degrees((self.pose[2] - truth[2] + math.pi) % (2 * math.pi) - math.pi)
            painter.drawText(QtCore.QPointF(8, 34), f"SLAM error vs odom: {err:.2f} m, {yaw_err:+.1f}°")
        if self.pose is None:
            text = "cuVSLAM - waiting for " + POSE_TOPIC
        elif not len(self.points):
            text = "cuVSLAM - no landmarks yet, drive the robot to build the map"
        elif not len(self.cells):
            text = "cuVSLAM - no landmarks in this height range" + height
        else:
            text = f"cuVSLAM 2D map - {len(self.cells)} cells" + height
        painter.drawText(QtCore.QPointF(8, 18), text)
        painter.drawText(QtCore.QRectF(0, 0, w - 8, h - 6), Qt.AlignRight | Qt.AlignBottom, f"grid {step:g} m")
        painter.end()
        super().paintEvent(event)

    def drawTrajectory(self, painter, path, pose, style, motion):
        """path: 軌跡點 (SLAM 座標)，pose: (x, y, yaw) = 旋轉中心位置。車子用共用圖案，機身顏色依 style。"""
        line = self.toPixel(path)
        painter.setPen(QtGui.QPen(QtGui.QColor(style["path"]), 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in line]))

        (cx, cy), = self.toPixel([pose[:2]])
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(-math.degrees(pose[2]))      # 畫面 y 向下，所以角度取負
        draw_robot(painter, self.scale, motion, QtGui.QColor(style["robot"]), min_length_px=16)
        painter.restore()

    def drawLegend(self, painter, h):
        items = [s for s, on in ((SLAM_STYLE, self.show_slam), (TRUTH_STYLE, self.show_truth)) if on]
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        for i, style in enumerate(reversed(items)):
            y = h - 12 - i * 16
            painter.setPen(QtGui.QPen(QtGui.QColor(style["path"]), 2))
            painter.drawLine(QtCore.QPointF(8, y), QtCore.QPointF(24, y))
            painter.setPen(QtGui.QPen(QtGui.QColor("white"), 1))
            painter.setBrush(QtGui.QColor(style["robot"]))
            painter.drawRect(QtCore.QRectF(27, y - 4, 9, 8))
            painter.setPen(QtGui.QColor("#333333"))
            painter.drawText(QtCore.QPointF(41, y + 4), style["name"])


class SlamSettingDialog(QtWidgets.QDialog):
    """Map viewer 的設定小視窗。

    1. 點雲高度：版面仿照 "Work time [09:00] ~ [13:30]"。勾選 Height filter 後，只畫 [下限] ~ [上限] m 的點；
       不勾選則顯示全部的點。數值一改，地圖立刻重畫。
    2. 軌跡：分別決定是否顯示 cuVSLAM 軌跡 (粉紅/紅) 與 odom 真實軌跡 (藍/深藍)，預設都顯示。

    點一下主視窗 (本視窗以外的任何地方) 就自動關閉，避免干擾操控；設定值會保留。
    """

    def __init__(self, slam_view, parent=None):
        super().__init__(parent)
        self.view = slam_view
        self.setWindowTitle("Setting")
        self.setModal(False)   # 非強制回應：開著時主視窗仍可操作

        self.enable_box = QtWidgets.QCheckBox("Height filter")
        self.min_spin = self._makeSpin(DEFAULT_HEIGHT[0])
        self.max_spin = self._makeSpin(DEFAULT_HEIGHT[1])
        self.count_label = QtWidgets.QLabel()
        self.count_label.setStyleSheet("color: #666666;")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Height"))
        row.addWidget(self.min_spin)
        row.addWidget(QtWidgets.QLabel("~"))
        row.addWidget(self.max_spin)
        row.addWidget(QtWidgets.QLabel("m"))
        row.addStretch(1)

        self.slam_box = self._makeTrajectoryBox(SLAM_STYLE, "cuVSLAM trajectory", self.view.show_slam)
        self.truth_box = self._makeTrajectoryBox(TRUTH_STYLE, "Odom trajectory (ground truth)", self.view.show_truth)
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.enable_box)
        layout.addLayout(row)
        layout.addWidget(self.count_label)
        layout.addWidget(line)
        layout.addWidget(self.slam_box)
        layout.addWidget(self.truth_box)
        for box in (self.slam_box, self.truth_box):
            box.toggled.connect(lambda _: self.view.setTrajectoryVisible(self.slam_box.isChecked(), self.truth_box.isChecked()))

        # 下限不可大於上限
        self.min_spin.valueChanged.connect(lambda v: self.max_spin.setMinimum(v))
        self.max_spin.valueChanged.connect(lambda v: self.min_spin.setMaximum(v))
        self.max_spin.setMinimum(self.min_spin.value())
        self.min_spin.setMaximum(self.max_spin.value())

        if self.view.height_range is not None:
            self.enable_box.setChecked(True)
            self.min_spin.setValue(self.view.height_range[0])
            self.max_spin.setValue(self.view.height_range[1])
        for signal in (self.enable_box.toggled, self.min_spin.valueChanged, self.max_spin.valueChanged):
            signal.connect(self.apply)

        # 點數會隨新的地圖變動，定時更新顯示
        self.count_timer = QtCore.QTimer(self)
        self.count_timer.timeout.connect(self.updateCount)
        self.count_timer.start(500)
        self.apply()

    # ---- 點到主視窗就關閉 ----
    def showEvent(self, event):
        QtWidgets.QApplication.instance().installEventFilter(self)
        super().showEvent(event)

    def hideEvent(self, event):
        QtWidgets.QApplication.instance().removeEventFilter(self)
        super().hideEvent(event)

    def eventFilter(self, obj, event):
        if (event.type() == QtCore.QEvent.MouseButtonPress and isinstance(obj, QtWidgets.QWidget)
                and obj.window() is not self):
            self.closed_at = time.monotonic()
            self.hide()
        return False               # 不攔截，這次點擊照常傳給主視窗

    def closedByClickJustNow(self):
        """剛剛 (0.5 秒內) 因為點到別處而關閉。點設定按鈕本身時用來避免「關掉又馬上打開」。"""
        return time.monotonic() - getattr(self, "closed_at", -10.0) < 0.5

    @staticmethod
    def _makeTrajectoryBox(style, text, checked):
        """勾選框，前面的小圖示 = 軌跡線顏色 + 車子顏色，兼作圖例。"""
        pix = QtGui.QPixmap(28, 12)
        pix.fill(Qt.transparent)
        p = QtGui.QPainter(pix)
        p.setPen(QtGui.QPen(QtGui.QColor(style["path"]), 2))
        p.drawLine(0, 6, 14, 6)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(style["robot"]))
        p.drawRect(16, 1, 11, 10)
        p.end()
        box = QtWidgets.QCheckBox(text)
        box.setIcon(QtGui.QIcon(pix))
        box.setIconSize(QtCore.QSize(28, 12))
        box.setChecked(checked)
        return box

    def _makeSpin(self, value):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(*HEIGHT_LIMITS)
        spin.setDecimals(2)
        spin.setSingleStep(0.05)
        spin.setValue(value)
        spin.setKeyboardTracking(False)   # 打字時不要每按一鍵就重畫，按 Enter 或離開欄位才套用
        return spin

    def apply(self):
        enabled = self.enable_box.isChecked()
        self.min_spin.setEnabled(enabled)
        self.max_spin.setEnabled(enabled)
        self.view.setHeightRange((self.min_spin.value(), self.max_spin.value()) if enabled else None)
        self.updateCount()

    def updateCount(self):
        self.count_label.setText(f"Shown points: {self.view.shown_count} / {len(self.view.points)}")
