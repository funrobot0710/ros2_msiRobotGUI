# -*- coding: utf-8 -*-
"""機器參數設定檔 (robot_config.yaml) 的讀取，以及所有畫面共用的機器人圖案。

用法：
    from .submodule import robot_config
    messages = robot_config.load()        # 程式啟動時呼叫一次，回傳 [(level, text), ...] 供記錄
    robot_config.ROBOT["Length"]          # 讀取參數
    robot_config.draw_robot(painter, px_per_m, motion)   # 畫機器人

機器人圖案 (參考 AMR.png)：黑色外框、紅色機身 (不透明度 75%)、黃色倒三角形標示朝向，
三角形底邊在車頭、頂點在旋轉中心。車頭兩側黃色線 = 前燈，車尾兩側紅色線 = 後燈：
前進時黃燈亮、紅燈暗；後退時紅燈亮、黃燈暗；停止時兩者都暗。
"""

import math
import os

import yaml
from PyQt5 import QtCore, QtGui
from PyQt5.QtCore import Qt

# (名稱, 預設值, 單位, 說明)
PARAMS = (
    ("Length", 0.62, "m", "長度"),
    ("Width", 0.58, "m", "寬度"),
    ("Height", 0.40, "m", "高度"),
    ("C2F", 0.23, "m", "旋轉中心到機器前端"),
    ("C2L", 0.29, "m", "旋轉中心到機器左端"),
    ("C2T", 0.30, "m", "旋轉中心到機器頂端"),
    ("StepHeight", 0.15, "m", "地面凸起高度"),
    ("StepGradient", 10.0, "deg", "地面坡面斜度"),
    ("Cliff", 0.10, "m", "地面凹洞深度"),
)
DEFAULTS = {name: value for name, value, _, _ in PARAMS}
UNITS = {name: unit for name, _, unit, _ in PARAMS}
LIMITS = {"m": (0.0, 2.5), "deg": (0.0, 90.0)}   # 公尺：0 < v <= 2.5；度：0 < v < 90
# 旋轉中心必須在車身內：(到邊距離, 該方向的總尺寸, 是否可以相等)
INSIDE = (("C2F", "Length", False), ("C2L", "Width", False), ("C2T", "Height", True))

CONFIG_NAME = "robot_config.yaml"
REPO_NAME = "ros2_msiRobotGUI"    # 設定檔放在這個原始碼資料夾的最上層 (與 setup.py 同層)
ENV_VAR = "MSI_ROBOT_CONFIG"

ROBOT = dict(DEFAULTS)     # 目前使用的參數，load() 之後更新
LOADED_FROM = None


def _source_candidates():
    """可能的原始碼設定檔位置：

    1. 直接從原始碼執行：本檔在 <repo>/msi_robot_gui/submodule/
    2. colcon 安裝後執行：本檔在 <ws>/install/msi_robot_gui/lib/pythonX/site-packages/msi_robot_gui/submodule/，
       往上找到 install 資料夾，對應的原始碼在 <ws>/src/ros2_msiRobotGUI/
    """
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(here, "..", "..", CONFIG_NAME)
    parts = here.split(os.sep)
    if "install" in parts:
        ws = os.sep.join(parts[:len(parts) - 1 - parts[::-1].index("install")])
        yield os.path.join(ws, "src", REPO_NAME, CONFIG_NAME)
        src = os.path.join(ws, "src")
        if os.path.isdir(src):     # 資料夾改過名字時：找含有 msi_robot_gui 套件的資料夾
            for name in sorted(os.listdir(src)):
                if os.path.isfile(os.path.join(src, name, "msi_robot_gui", "robot_ui.py")):
                    yield os.path.join(src, name, CONFIG_NAME)


def config_path():
    """實際讀取的檔案：環境變數 MSI_ROBOT_CONFIG > src/ros2_msiRobotGUI/robot_config.yaml。"""
    path = os.environ.get(ENV_VAR)
    if path:
        return os.path.expanduser(path)
    for path in _source_candidates():
        if os.path.isfile(path):
            return os.path.realpath(path)     # 不能用 normpath：路徑經過 symlink (build/) 時，".." 會被算錯
    raise FileNotFoundError(f"找不到 {REPO_NAME}/{CONFIG_NAME} (也可用環境變數 {ENV_VAR} 指定)")


def validate(raw):
    """raw: YAML 讀出來的 dict。回傳 (參數 dict, [(level, text), ...])。"""
    messages = []
    cfg = dict(DEFAULTS)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        return cfg, [("warn", "設定檔格式錯誤 (應為「名稱: 數值」)，全部使用預設值")]
    for key in raw:
        if key not in DEFAULTS:
            messages.append(("warn", f"未知的參數 {key}，已忽略 (可用：{', '.join(DEFAULTS)})"))
    for name, default, unit, _ in PARAMS:
        if name not in raw:
            messages.append(("warn", f"{name} 未設定，使用預設值 {default:g} {unit}"))
            continue
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            messages.append(("warn", f"{name} = {value!r} 不是數字，使用預設值 {default:g} {unit}"))
            continue
        low, high = LIMITS[unit]
        ok = low < value <= high if unit == "m" else low < value < high
        if not ok:
            rule = f"> {low:g} 且 <= {high:g}" if unit == "m" else f"> {low:g} 且 < {high:g}"
            messages.append(("warn", f"{name} = {value:g} {unit} 超出範圍 (必須 {rule})，使用預設值 {default:g} {unit}"))
            continue
        cfg[name] = float(value)
    for dist, size, equal_ok in INSIDE:
        inside = cfg[dist] <= cfg[size] if equal_ok else cfg[dist] < cfg[size]
        if not inside:
            fallback = DEFAULTS[dist] if DEFAULTS[dist] < cfg[size] else cfg[size] / 2
            sign = "<=" if equal_ok else "<"
            messages.append(("warn", f"{dist} = {cfg[dist]:g} m 必須 {sign} {size} = {cfg[size]:g} m (旋轉中心要在車身內)，"
                                     f"改用 {fallback:g} m"))
            cfg[dist] = fallback
    return cfg, messages


def load(path=None):
    """讀取設定檔，更新 ROBOT。回傳 [(level, text), ...]，level = "info" 或 "warn"。"""
    global LOADED_FROM
    messages = []
    try:
        if path is None:
            path = config_path()
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        cfg, problems = validate(raw)
        messages += problems
        LOADED_FROM = path
    except (OSError, yaml.YAMLError) as e:
        cfg = dict(DEFAULTS)
        messages.append(("warn", f"無法讀取設定檔{' ' + path if path else ''}：{e}；全部使用預設值"))
        LOADED_FROM = None
    ROBOT.clear()
    ROBOT.update(cfg)
    values = ", ".join(f"{name}={cfg[name]:g}{'°' if UNITS[name] == 'deg' else ''}" for name in DEFAULTS)
    messages.append(("info", f"機器參數 ({LOADED_FROM or '預設值'})：{values}"))
    return messages


# ======================== 機器人圖案 ========================
BODY_COLOR = QtGui.QColor(225, 25, 25)
BODY_OPACITY = 0.75
OUTLINE_COLOR = QtGui.QColor("black")
ARROW_COLOR = QtGui.QColor(255, 220, 0)
HEAD_ON, HEAD_OFF = QtGui.QColor(255, 225, 0), QtGui.QColor(150, 130, 0, 110)    # 前燈 (黃)
TAIL_ON, TAIL_OFF = QtGui.QColor(255, 20, 20), QtGui.QColor(110, 20, 20, 110)    # 後燈 (紅)
LIGHT_RATIO = 0.28         # 每段燈條長度 = 寬度 x 0.28，位於車頭/車尾的兩個角落


def _geometry(px_per_m, min_length_px):
    s = px_per_m
    if min_length_px and ROBOT["Length"] * s < min_length_px:
        s = min_length_px / ROBOT["Length"]           # 縮得很小時維持最小尺寸，才看得清楚
    front, back = ROBOT["C2F"] * s, (ROBOT["C2F"] - ROBOT["Length"]) * s
    left, right = -ROBOT["C2L"] * s, (ROBOT["Width"] - ROBOT["C2L"]) * s   # 畫面 y 向下：機器人左方 = -y
    line = max(1.0, min(3.0, 0.025 * s))
    light = max(2.0, 0.025 * s)
    return s, front, back, left, right, line, light


def _light_offset(line, light):
    """車燈中心線離外框中心線的距離：外框一半 + 一點空隙 + 燈條一半 (同 AMR.png，燈條與外框分開)。"""
    return line / 2 + max(1.0, line) + light / 2


def robot_extent(px_per_m, min_length_px=0):
    """圖案 (含車燈) 離旋轉中心最遠的距離 (px)。"""
    s, front, back, left, right, line, light = _geometry(px_per_m, min_length_px)
    gap = _light_offset(line, light) + light / 2
    return math.hypot(max(abs(front), abs(back)) + gap, max(abs(left), abs(right))) + line


def draw_robot(painter, px_per_m, motion=0, body_color=None, min_length_px=0):
    """畫機器人。呼叫前 painter 要先平移到旋轉中心、旋轉到 +x = 機器人前方 (+y = 機器人右方)。

    px_per_m: 每公尺幾個像素；motion: +1 前進、-1 後退、0 停止；
    body_color: 機身顏色 (預設紅色)；min_length_px: 車長最少幾個像素。
    """
    s, front, back, left, right, line, light = _geometry(px_per_m, min_length_px)
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)

    # 機身
    color = QtGui.QColor(body_color if body_color is not None else BODY_COLOR)
    color.setAlphaF(BODY_OPACITY)
    pen = QtGui.QPen(OUTLINE_COLOR, line)
    pen.setJoinStyle(Qt.MiterJoin)
    painter.setPen(pen)
    painter.setBrush(color)
    painter.drawRect(QtCore.QRectF(back, left, front - back, right - left))

    # 黃色倒三角形：底邊在車頭，頂點在旋轉中心
    half = min(0.65 * ROBOT["C2F"], 0.40 * ROBOT["Width"]) * s
    painter.setBrush(ARROW_COLOR)
    painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(0, 0), QtCore.QPointF(front, -half), QtCore.QPointF(front, half)]))

    # 車燈：畫在外框外側的兩個角落
    seg = LIGHT_RATIO * (right - left)
    off = _light_offset(line, light)
    for x, on, lit, dim in ((front + off, motion > 0, HEAD_ON, HEAD_OFF), (back - off, motion < 0, TAIL_ON, TAIL_OFF)):
        pen = QtGui.QPen(lit if on else dim, light)
        pen.setCapStyle(Qt.FlatCap)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(x, left), QtCore.QPointF(x, left + seg))
        painter.drawLine(QtCore.QPointF(x, right - seg), QtCore.QPointF(x, right))
    painter.restore()


def robot_pixmap(px_per_m, angle_deg, motion=0, body_color=None, min_length_px=0):
    """把機器人畫成一張正方形 QPixmap，旋轉中心在圖的正中央。

    angle_deg: 畫面上的旋轉角度，順時針為正 (0 = 車頭朝右)。
    """
    r = robot_extent(px_per_m, min_length_px)
    side = int(math.ceil(2 * r)) + 2
    pix = QtGui.QPixmap(side, side)
    pix.fill(Qt.transparent)
    painter = QtGui.QPainter(pix)
    painter.translate(side / 2, side / 2)
    painter.rotate(angle_deg)
    draw_robot(painter, px_per_m, motion, body_color, min_length_px)
    painter.end()
    return pix


class MotionEstimator:
    """由連續的位置估算前進/後退：取最近約 0.3 秒的位移，投影到車頭方向。"""

    def __init__(self, speed=0.02, window=0.3):
        self.speed, self.window = speed, window     # m/s 門檻；估算時間窗 (秒)
        self.history = []
        self.motion = 0

    def update(self, x, y, yaw, stamp):
        """yaw: 逆時針為正 (rad)，stamp: 秒。回傳 +1 前進、-1 後退、0 停止。"""
        if self.history and stamp < self.history[-1][0]:
            self.history = []                         # 時間倒退 (模擬重播)
        self.history.append((stamp, x, y))
        while len(self.history) > 2 and stamp - self.history[1][0] >= self.window:
            self.history.pop(0)
        t0, x0, y0 = self.history[0]
        dt = stamp - t0
        if dt <= 1e-3:
            return self.motion
        v = ((x - x0) * math.cos(yaw) + (y - y0) * math.sin(yaw)) / dt
        if v > self.speed:
            self.motion = 1
        elif v < -self.speed:
            self.motion = -1
        elif abs(v) < self.speed / 2:
            self.motion = 0                           # 門檻之間保持原狀態，避免閃爍
        return self.motion
