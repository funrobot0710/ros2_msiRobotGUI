# -*- coding: utf-8 -*-
"""俯視圖：以機器人為中心顯示 2D 雷射 (sensor_msgs/LaserScan) 的掃描點。

畫面上方 = 機器人前方 (+X)，畫面左方 = 機器人左方 (+Y)，單位公尺。
"""

import math

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

# 雷射在機器人座標的安裝位置 (x, y, yaw)，取自 C901_006.usd 的 front_lidar / back_lidar
# 若 USD 內移動了雷射，這裡要一起改
LASERS = {
    0: {"name": "Front", "topic": "/front/scan", "mount": (0.129, 0.202, math.pi / 2), "color": "#0077b6"},
    1: {"name": "Rear", "topic": "/rear/scan", "mount": (-0.319, -0.202, -math.pi / 2), "color": "#2e8b2e"},
}

# 車身範圍 (x_min, x_max, y_min, y_max)
ROBOT_BODY = (-0.40, 0.24, -0.30, 0.30)

# 可選的顯示半徑與格線間距 (公尺)
VIEW_RANGES = ((2.5, 0.5), (5.0, 1.0), (10.0, 2.0), (15.0, 5.0), (30.0, 5.0))


def scan_to_robot(msg, mount):
    """把 LaserScan 的有效量測點轉成機器人座標，回傳 N x 2 陣列。"""
    ranges = np.asarray(msg.ranges, dtype=float)
    angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
    # Isaac Sim 用 -1 表示沒有打到東西
    valid = np.isfinite(ranges) & (ranges > 0) & (ranges >= msg.range_min) & (ranges < msg.range_max)
    ranges = ranges[valid]
    x0, y0, yaw = mount
    angles = angles[valid] + yaw
    return np.column_stack((x0 + ranges * np.cos(angles), y0 + ranges * np.sin(angles)))


class LaserView(QtWidgets.QFrame):
    def __init__(self, laser_ids, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.laser_ids = tuple(laser_ids)
        self.points = {}        # laser_id -> N x 2 (機器人座標)
        self.range_index = 0

    def setLasers(self, laser_ids):
        self.laser_ids = tuple(laser_ids)
        self.updateRange()
        self.update()

    def setPoints(self, laser_id, points):
        self.points[laser_id] = points
        if laser_id in self.laser_ids:
            self.updateRange()
            self.update()

    def updateRange(self):
        """依最遠的點自動選擇顯示範圍；縮小範圍時留餘裕，避免來回跳動。"""
        far = 0.0
        for laser_id in self.laser_ids:
            pts = self.points.get(laser_id)
            if pts is not None and len(pts):
                far = max(far, float(np.hypot(pts[:, 0], pts[:, 1]).max()))
        last = len(VIEW_RANGES) - 1
        while self.range_index < last and far > VIEW_RANGES[self.range_index][0]:
            self.range_index += 1
        while self.range_index > 0 and far < VIEW_RANGES[self.range_index - 1][0] * 0.9:
            self.range_index -= 1

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        area = QtCore.QRectF(self.contentsRect())
        painter.setClipRect(area)
        painter.fillRect(area, QtGui.QColor("white"))

        radius, step = VIEW_RANGES[self.range_index]
        scale = (min(area.width(), area.height()) / 2 - 4) / radius
        cx, cy = area.center().x(), area.center().y()

        # 距離圈與十字線
        painter.setPen(QtGui.QPen(QtGui.QColor("#d0d0d0"), 1))
        for i in range(1, int(round(radius / step)) + 1):
            painter.drawEllipse(QtCore.QPointF(cx, cy), i * step * scale, i * step * scale)
        painter.drawLine(QtCore.QPointF(area.left(), cy), QtCore.QPointF(area.right(), cy))
        painter.drawLine(QtCore.QPointF(cx, area.top()), QtCore.QPointF(cx, area.bottom()))

        # 車身，三角形指向前方
        x_min, x_max, y_min, y_max = ROBOT_BODY
        painter.setPen(QtGui.QPen(QtGui.QColor("#555555"), 1))
        painter.setBrush(QtGui.QColor("#c8c8c8"))
        painter.drawRect(QtCore.QRectF(cx - y_max * scale, cy - x_max * scale,
                                       (y_max - y_min) * scale, (x_max - x_min) * scale))
        painter.setBrush(QtGui.QColor("#555555"))
        painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx, cy - x_max * scale),
                                             QtCore.QPointF(cx - 0.12 * scale, cy),
                                             QtCore.QPointF(cx + 0.12 * scale, cy)]))

        # 雷射點
        for laser_id in self.laser_ids:
            pts = self.points.get(laser_id)
            if pts is None or not len(pts):
                continue
            pen = QtGui.QPen(QtGui.QColor(LASERS[laser_id]["color"]), 3)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(QtGui.QPolygonF([QtCore.QPointF(cx - y * scale, cy - x * scale) for x, y in pts]))

        # 文字：雷射名稱、範圍
        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        y = area.top() + 16
        for laser_id in self.laser_ids:
            info = LASERS[laser_id]
            pts = self.points.get(laser_id)
            text = info["name"] + " laser"
            if pts is None:
                text += " - waiting for " + info["topic"]
            elif not len(pts):
                text += " - no obstacle in range"
            painter.setPen(QtGui.QColor(info["color"]))
            painter.drawText(QtCore.QPointF(area.left() + 8, y), text)
            y += 16
        painter.setPen(QtGui.QColor("#555555"))
        painter.drawText(area.adjusted(0, 0, -8, -4), Qt.AlignRight | Qt.AlignBottom, f"ring {step:g} m")
