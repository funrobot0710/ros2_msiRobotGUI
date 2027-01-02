# -*- coding: utf-8 -*-
"""SLAM 面板的 Get map：依地名與寬度，從 OpenStreetMap 擷取 Map viewer 的地圖。

擷取結果存成 feather/maps/map_<地名>_<寬度>m.png，並寫入 feather/maps/current_map.json，
GUI 下次啟動時以它為預設地圖。刪除 current_map.json 就會回到內建地圖。
"""
import json
import math
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request

from PyQt5 import QtCore, QtGui, QtWidgets

MAPS_DIR     = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'feather/maps')
CURRENT_FILE = os.path.join(MAPS_DIR, 'current_map.json')
CACHE_DIR    = os.path.join(os.path.expanduser('~'), '.cache', 'msi_robot_gui', 'tiles')

# 內建地圖：只有寬度是量測值；世界座標 (0, 0) 落在像素 (900, 497) (由左上角算起)
BUILTIN_MAP = {"file": "map_ChungHsing_Fixed.png", "width_m": 1270.0, "zero_pixel": [900, 497]}

MAP_W, MAP_H = 1512, 1228             # px，輸出尺寸 (與內建地圖相同)
WIDTH_MIN, WIDTH_MAX, WIDTH_DEFAULT = 200, 50000, 1270   # m
TILE, ZOOM_MAX = 256, 19
EARTH = 40075016.686                  # m，赤道周長
TIMEOUT = 10                          # s，每次連線
HEADERS = {"User-Agent": "map-image-builder/1.0", "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}
SEARCH_URL = "https://nominatim.openstreetmap.org/search?"
TILE_URL   = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ATTRIBUTION = "© OpenStreetMap contributors"     # 授權要求，不可移除


class CaptureError(Exception):
    """可以直接顯示給使用者的錯誤。"""


class Cancelled(Exception):
    pass


# ---- 預設地圖 ----
def load_current():
    """回傳 {"file": 完整路徑, "width_m", "zero_pixel"}；設定檔不存在或無效時使用內建地圖。"""
    try:
        with open(CURRENT_FILE, encoding='utf-8') as f:
            raw = json.load(f)
        path  = os.path.join(MAPS_DIR, os.path.basename(raw["file"]))
        width = float(raw["width_m"])
        zero  = [float(v) for v in raw["zero_pixel"]]
        if os.path.isfile(path) and math.isfinite(width) and width > 0 and len(zero) == 2 \
                and not QtGui.QImage(path).isNull():
            return {"file": path, "width_m": width, "zero_pixel": zero}
        print(f"[map] {CURRENT_FILE} 無效，使用內建地圖")
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"[map] 無法讀取 {CURRENT_FILE} ({e})，使用內建地圖")
    return dict(BUILTIN_MAP, file=os.path.join(MAPS_DIR, BUILTIN_MAP["file"]))


def save_current(info):
    tmp = CURRENT_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(dict(info, file=os.path.basename(info["file"])), f, ensure_ascii=False, indent=2)
    os.replace(tmp, CURRENT_FILE)


# ---- 擷取 ----
def _download(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=TIMEOUT) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise CaptureError(f"地圖伺服器回應錯誤 (HTTP {e.code})，請稍後再試")
    except (urllib.error.URLError, OSError):
        raise CaptureError("無法連線到 OpenStreetMap，請檢查網路")


def find_place(text):
    """地名或「緯度,經度」-> (lat, lon, 完整地址)。"""
    m = re.fullmatch(r'\s*([-+]?\d+(?:\.\d+)?)\s*[,，]\s*([-+]?\d+(?:\.\d+)?)\s*', text)
    if m:
        lat, lon, address = float(m.group(1)), float(m.group(2)), text.strip()
    else:
        query = urllib.parse.urlencode({"q": text, "format": "json", "limit": 1})
        try:
            found = json.loads(_download(SEARCH_URL + query))
            if not found:
                raise CaptureError(f"找不到「{text}」，請換個名稱或輸入「緯度,經度」")
            lat, lon, address = float(found[0]["lat"]), float(found[0]["lon"]), found[0]["display_name"]
        except (ValueError, KeyError, TypeError):
            raise CaptureError("地名查詢的回應格式錯誤，請稍後再試")
    if abs(lat) > 85 or abs(lon) > 180:
        raise CaptureError("座標超出範圍 (緯度 ±85，經度 ±180)")
    return lat, lon, address


def _tile(z, x, y):
    path = os.path.join(CACHE_DIR, f"{z}_{x}_{y}.png")
    image = QtGui.QImage(path)
    if image.isNull():
        data  = _download(TILE_URL.format(z=z, x=x, y=y))
        image = QtGui.QImage.fromData(data)
        if image.isNull():
            raise CaptureError("下載的圖磚無法讀取，請稍後再試")
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)
    return image


def capture(place, width_m, progress=lambda done, total: None, cancelled=lambda: False):
    """擷取以 place 為中心、寬 width_m 公尺的地圖並存檔，回傳地圖資訊 dict。"""
    lat, lon, address = find_place(place)
    resolution = width_m / MAP_W                              # m/px
    ground = EARTH * math.cos(math.radians(lat)) / TILE       # zoom 0 的 m/px
    zoom   = max(0, min(ZOOM_MAX, round(math.log2(ground / resolution))))
    n      = 2 ** zoom
    scale  = resolution / (ground / n)                        # 每個輸出像素 = 幾個圖磚像素
    rad    = math.radians(lat)
    cx = (lon + 180) / 360 * n * TILE
    cy = (1 - math.asinh(math.tan(rad)) / math.pi) / 2 * n * TILE
    left, top = cx - MAP_W / 2 * scale, cy - MAP_H / 2 * scale
    xs = range(math.floor(left / TILE), math.floor((left + MAP_W * scale) / TILE) + 1)
    ys = [y for y in range(math.floor(top / TILE), math.floor((top + MAP_H * scale) / TILE) + 1) if 0 <= y < n]

    # 先以原始解析度拼好再一次縮放，避免圖磚之間出現接縫
    mosaic = QtGui.QImage(len(xs) * TILE, len(ys) * TILE, QtGui.QImage.Format_RGB32)
    mosaic.fill(QtCore.Qt.white)
    painter = QtGui.QPainter(mosaic)
    try:
        total = len(xs) * len(ys)
        progress(0, total)
        for i, (x, y) in enumerate((x, y) for x in xs for y in ys):
            if cancelled():
                raise Cancelled()
            painter.drawImage((x - xs[0]) * TILE, (y - ys[0]) * TILE, _tile(zoom, x % n, y))
            progress(i + 1, total)
    finally:
        painter.end()

    source = mosaic.copy(round(left - xs[0] * TILE), round(top - ys[0] * TILE), round(MAP_W * scale), round(MAP_H * scale))
    image  = source.scaled(MAP_W, MAP_H, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
    painter = QtGui.QPainter(image)
    font = painter.font()
    font.setPixelSize(13)
    painter.setFont(font)
    box = painter.fontMetrics().boundingRect(ATTRIBUTION).adjusted(0, 0, 10, 6)
    box.moveBottomRight(QtCore.QPoint(MAP_W - 1, MAP_H - 1))
    painter.fillRect(box, QtCore.Qt.white)
    painter.setPen(QtGui.QColor(60, 60, 60))
    painter.drawText(box, QtCore.Qt.AlignCenter, ATTRIBUTION)
    painter.end()

    name = re.sub(r'[^\w\-.]+', '_', place).strip('_.')[:40] or 'place'
    path = os.path.join(MAPS_DIR, f"map_{name}_{width_m:g}m.png")
    if cancelled():
        raise Cancelled()
    if not image.save(path + '.tmp', 'PNG'):
        raise CaptureError(f"無法寫入 {path}")
    os.replace(path + '.tmp', path)
    return {"file": path, "width_m": float(width_m), "zero_pixel": [MAP_W / 2, MAP_H / 2],
            "place": place, "address": address, "lat": lat, "lon": lon}


# ---- 視窗 ----
class GetMapDialog(QtWidgets.QDialog):
    """輸入地名與寬度，在背景擷取；完成時送出 captured(地圖資訊 dict)。"""
    captured  = QtCore.pyqtSignal(dict)
    _progress = QtCore.pyqtSignal(int, int, int)      # 工作編號, 已完成, 總數
    _finished = QtCore.pyqtSignal(int, object, str)   # 工作編號, 地圖資訊 (失敗為 None), 錯誤訊息

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Get map")
        self.setMinimumWidth(380)
        self.job    = 0
        self.cancel = None       # 擷取中：threading.Event

        self.place_edit = QtWidgets.QLineEdit()
        self.place_edit.setPlaceholderText("例如：台北101，或 25.0338,121.5645")
        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(WIDTH_MIN, WIDTH_MAX)
        self.width_spin.setSingleStep(100)
        self.width_spin.setSuffix(" m")
        self.width_spin.setValue(WIDTH_DEFAULT)
        self.capture_button = QtWidgets.QPushButton("擷取")
        self.capture_button.setDefault(True)
        self.bar = QtWidgets.QProgressBar()
        self.status = QtWidgets.QLabel("地名會成為地圖中心，也就是世界座標 (0, 0)")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(self.status.fontMetrics().lineSpacing() * 4)   # 完整地址可能有好幾行
        self.status.setAlignment(QtCore.Qt.AlignTop)

        form = QtWidgets.QFormLayout(self)
        form.addRow("地名 (座標中心)", self.place_edit)
        form.addRow("擷取寬度", self.width_spin)
        form.addRow(self.capture_button)
        form.addRow(self.bar)
        form.addRow(self.status)

        self.capture_button.clicked.connect(self.start)
        self._progress.connect(self.on_progress)
        self._finished.connect(self.on_finished)

    def start(self):
        if self.cancel is not None:
            return
        place, width = self.place_edit.text().strip(), self.width_spin.value()
        if not place:
            self.status.setText("請輸入地名")
            return
        self.job += 1
        self.cancel = threading.Event()
        self.capture_button.setEnabled(False)
        self.bar.setRange(0, 0)
        self.status.setText(f"正在查詢「{place}」…")
        threading.Thread(target=self.work, args=(self.job, place, width, self.cancel), daemon=True).start()

    def work(self, job, place, width, cancel):
        """背景執行緒：只透過 signal 與畫面溝通。"""
        info, error = None, ""
        try:
            info = capture(place, width, lambda done, total: self._progress.emit(job, done, total), cancel.is_set)
        except Cancelled:
            return
        except CaptureError as e:
            error = str(e)
        except Exception as e:
            error = f"擷取失敗：{e}"
        self._finished.emit(job, info, error)

    def on_progress(self, job, done, total):
        if job == self.job and self.cancel is not None:
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            self.status.setText(f"下載地圖 {done}/{total}")

    def on_finished(self, job, info, error):
        if job != self.job or self.cancel is None:
            return                # 已取消
        self.stop()
        self.status.setText(error or f"完成：{info['address']}")
        if info:
            self.captured.emit(info)

    def stop(self):
        if self.cancel is not None:
            self.cancel.set()
            self.cancel = None
        self.capture_button.setEnabled(True)
        self.bar.setRange(0, 1)
        self.bar.reset()

    def hideEvent(self, event):
        if not event.spontaneous() and self.cancel is not None:   # 關閉視窗 = 取消；最小化不取消
            self.stop()
            self.status.setText("已取消")
        super().hideEvent(event)
