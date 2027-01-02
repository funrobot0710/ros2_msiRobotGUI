# -*- coding: utf-8 -*-
"""無人機操作視窗：左右兩個九宮格，由 Move to target 的 Drone 按鈕開啟。

    左：升降 / 左右轉           右：前後 / 左右平移
    ↖  ↑  ↗                   ↖  ↑  ↗
    ⟲  ■  ⟳                   ←  ■  →
    ↙  ↓  ↘                   ↙  ↓  ↘

與 Remote control 相同，每按一次速度增加一格 (Inc 的 lv / av)，會持續移動直到按下紅色的停止。
鍵盤 (本視窗在最前面時)：W/S 上升/下降、A/D 左轉/右轉、方向鍵 前後左右平移、空白鍵 停止。
"""

import os

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

ICONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feather", "icons")
KEY, GAP = 50, 5      # 按鍵大小與間隔 (px)

# 圖示, 提示文字, 方向 (前, 左, 上, 左轉)；方向 None = 停止。由左上到右下排列
LIFT_KEYS = (
    ("arrow-up-left", "上升 + 左轉", (0, 0, 1, 1)),
    ("arrow-up", "上升 (W)", (0, 0, 1, 0)),
    ("arrow-up-right", "上升 + 右轉", (0, 0, 1, -1)),
    ("rotate-ccw", "左轉 (A)", (0, 0, 0, 1)),
    (None, "停止，原地懸停 (空白鍵)", None),
    ("rotate-cw", "右轉 (D)", (0, 0, 0, -1)),
    ("arrow-down-left", "下降 + 左轉", (0, 0, -1, 1)),
    ("arrow-down", "下降 (S)", (0, 0, -1, 0)),
    ("arrow-down-right", "下降 + 右轉", (0, 0, -1, -1)),
)
MOVE_KEYS = (
    ("arrow-up-left", "前進 + 左移", (1, 1, 0, 0)),
    ("arrow-up", "前進 (↑)", (1, 0, 0, 0)),
    ("arrow-up-right", "前進 + 右移", (1, -1, 0, 0)),
    ("arrow-left", "左移 (←)", (0, 1, 0, 0)),
    (None, "停止，原地懸停 (空白鍵)", None),
    ("arrow-right", "右移 (→)", (0, -1, 0, 0)),
    ("arrow-down-left", "後退 + 左移", (-1, 1, 0, 0)),
    ("arrow-down", "後退 (↓)", (-1, 0, 0, 0)),
    ("arrow-down-right", "後退 + 右移", (-1, -1, 0, 0)),
)
SHORTCUTS = {
    Qt.Key_W: (0, 0, 1, 0), Qt.Key_S: (0, 0, -1, 0), Qt.Key_A: (0, 0, 0, 1), Qt.Key_D: (0, 0, 0, -1),
    Qt.Key_Up: (1, 0, 0, 0), Qt.Key_Down: (-1, 0, 0, 0), Qt.Key_Left: (0, 1, 0, 0), Qt.Key_Right: (0, -1, 0, 0),
}


class DronePanel(QtWidgets.QDialog):
    moved = QtCore.pyqtSignal(int, int, int, int)     # 前, 左, 上, 左轉：各為 -1 / 0 / +1
    stopped = QtCore.pyqtSignal()
    closed = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Drone control")
        self.setModal(False)           # 開著時主視窗仍可操作
        self.buttons = {}              # (左右, 方向) -> 按鍵

        pads = QtWidgets.QHBoxLayout()
        pads.setSpacing(24)
        pads.addLayout(self._makePad("lift", "升降 / 左右轉", LIFT_KEYS))
        pads.addLayout(self._makePad("move", "前後 / 左右平移", MOVE_KEYS))

        self.speed_label = QtWidgets.QLabel()
        self.speed_label.setAlignment(Qt.AlignCenter)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(pads)
        layout.addWidget(self.speed_label)
        layout.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)
        self.showSpeed(0.0, 0.0, 0.0, 0.0)

    def _makePad(self, side, title, keys):
        label = QtWidgets.QLabel(title)
        label.setAlignment(Qt.AlignCenter)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(GAP)
        for i, (icon, tip, direction) in enumerate(keys):
            button = QtWidgets.QPushButton()
            button.setFixedSize(KEY, KEY)
            button.setFocusPolicy(Qt.NoFocus)        # 方向鍵與空白鍵留給本視窗的鍵盤操作
            button.setToolTip(tip)
            if direction is None:
                button.setStyleSheet(f"QPushButton {{background-color: #ff0000; border-radius: {KEY // 2}px;}}"
                                     "QPushButton:hover {border: 1px solid #FFF;} QPushButton:pressed {background-color: #b00000;}")
                button.clicked.connect(lambda _: self.stopped.emit())
            else:
                button.setObjectName("styleGroup1")  # 樣式沿用主視窗
                button.setIcon(QtGui.QIcon(os.path.join(ICONS_DIR, icon + ".svg")))
                button.setIconSize(QtCore.QSize(24, 24))
                button.clicked.connect(lambda _, d=direction: self.moved.emit(*d))
            self.buttons[(side, direction)] = button
            grid.addWidget(button, i // 3, i % 3)
        box = QtWidgets.QVBoxLayout()
        box.addWidget(label)
        box.addLayout(grid)
        return box

    def showSpeed(self, forward, left, up, turn):
        self.speed_label.setText(f"前 {forward:+.2f}　左 {left:+.2f}　上 {up:+.2f} m/s　左轉 {turn:+.2f} rad/s")

    def keyPressEvent(self, event):
        if event.key() in SHORTCUTS:
            if not event.isAutoRepeat():             # 按住不放只算一次，避免速度一直累加
                self.moved.emit(*SHORTCUTS[event.key()])
        elif event.key() == Qt.Key_Space:
            self.stopped.emit()
        else:
            super().keyPressEvent(event)             # Esc 關閉視窗

    def hideEvent(self, event):
        super().hideEvent(event)
        if not event.spontaneous():                  # 使用者關閉視窗 (不含最小化)
            self.closed.emit()
