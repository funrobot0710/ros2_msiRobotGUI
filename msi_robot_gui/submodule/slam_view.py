# -*- coding: utf-8 -*-
"""俯視圖：把 cuVSLAM 的 3D 特徵點 (landmarks) 投影到 XY 平面，畫成 2D 地圖。

座標是 SLAM 的 world：原點 = cuVSLAM 啟動時的車子位置，右 = +X、上 = +Y，單位公尺。
滾輪縮放、左鍵拖曳平移、雙擊恢復自動顯示全圖。
"""

import math

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

LANDMARKS_TOPIC = "/visual_slam/vis/landmarks_cloud"
POSE_TOPIC = "/visual_slam/vis/slam_odometry"

CELL = 0.05            # m，2D 地圖的格子大小
PATH_STEP = 0.05       # m，移動超過此距離才記錄一個軌跡點
MIN_SCALE, MAX_SCALE, DEFAULT_SCALE = 2.0, 400.0, 40.0   # px/m
GRID_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


class SlamView(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.scale = DEFAULT_SCALE
        self.center = (0.0, 0.0)   # 畫面中心的 SLAM 座標
        self.auto_fit = True
        self.drag_pos = None
        self.clearMap()

    # ---------------- 資料 ----------------
    def clearMap(self):
        self.cells = np.empty((0, 2))      # 有特徵點的格子中心 (x, y)
        self.path = []
        self.pose = None           # (x, y, yaw)
        self.stamp = None
        self.update()

    def setPoints(self, xyz):
        """xyz: N x 3，SLAM world 座標。cuVSLAM 每次都送整張地圖，所以直接取代舊的。

        不依高度區分地面與障礙物：SLAM 的高度與傾斜會飄移，分出來的結果不可靠。
        """
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        xyz = xyz[np.isfinite(xyz).all(axis=1) & (np.abs(xyz) < 10000).all(axis=1)]
        self.cells = (np.unique(np.floor(xyz[:, :2] / CELL), axis=0) + 0.5) * CELL
        self.update()

    def setPose(self, x, y, yaw, stamp):
        if self.pose is not None:
            # 模擬重播 (時間倒退) 或 cuVSLAM 重開 (突然跳回原點)：舊地圖的座標已失效
            restarted = math.hypot(x, y) < 0.2 and math.hypot(x - self.pose[0], y - self.pose[1]) > 1.0
            if stamp < self.stamp - 1.0 or restarted:
                self.clearMap()
        self.pose, self.stamp = (x, y, yaw), stamp
        if not self.path or math.hypot(x - self.path[-1][0], y - self.path[-1][1]) > PATH_STEP:
            self.path.append((x, y))
        self.update()

    # ---------------- 視角 ----------------
    def zoom(self, factor):
        self.auto_fit = False
        self.scale = min(MAX_SCALE, max(MIN_SCALE, self.scale * factor))
        self.update()

    def centerRobot(self):
        if self.pose is not None:
            self.auto_fit = False
            self.center = self.pose[:2]
            self.update()

    def fitAll(self, points):
        """顯示全部的點；忽略最外側 1%，避免少數錯誤的遠點把地圖縮得太小。"""
        low, high = np.zeros(2), np.zeros(2)
        if len(points):
            low, high = np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)
        if self.path:
            path = np.array(self.path + [self.pose[:2]])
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

        # 軌跡與車子
        if self.pose is not None:
            line = self.toPixel(self.path + [self.pose[:2]])
            painter.setPen(QtGui.QPen(QtGui.QColor("#2e8b2e"), 2))
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in line]))
            painter.save()
            painter.translate(*line[-1])
            painter.rotate(-math.degrees(self.pose[2]))
            painter.setPen(QtGui.QPen(QtGui.QColor("white"), 1))
            painter.setBrush(QtGui.QColor("#cd1010"))
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(10, 0), QtCore.QPointF(-7, 7), QtCore.QPointF(-7, -7)]))
            painter.restore()

        # 文字
        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#333333"))
        if self.pose is None:
            text = "cuVSLAM - waiting for " + POSE_TOPIC
        elif not len(self.cells):
            text = "cuVSLAM - no landmarks yet, drive the robot to build the map"
        else:
            text = f"cuVSLAM 2D map - {len(self.cells)} cells"
        painter.drawText(QtCore.QPointF(8, 18), text)
        painter.drawText(QtCore.QRectF(0, 0, w - 8, h - 6), Qt.AlignRight | Qt.AlignBottom, f"grid {step:g} m")
        painter.end()
        super().paintEvent(event)
