"""Qt viewer of the live model on a latitude/longitude grid or rotatable globe."""
import sys
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout,
                               QLabel, QMainWindow, QPushButton, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)

from .climate import ClimateModel
from .experiments import Forcing
from .surface import surface_temperature


VARIABLES = {
    "地表温度 (K)": ("skin", 240, 310),
    "气温 (K)": ("temperature", 200, 310),
    "比湿 (g/kg)": ("humidity", 0, 20),
    "东西风 (m/s)": ("u", -40, 40),
}
COLORS = np.array([[33, 55, 106], [42, 113, 159], [104, 182, 193],
                   [239, 228, 171], [228, 149, 87], [165, 56, 57]], dtype=float)


def frame_of(model, state):
    f = model.core.fields(state.atmosphere)
    return dict(date=model.clock.date(state.steps*model.dt).isoformat(), latitude=model.grid.latitude,
                land=state.surface.land_mask,
                sigma=model.core.sigma, skin=surface_temperature(state.surface).copy(),
                temperature=f["temperature"], humidity=f["humidity"] * 1000, u=f["u"])


def render(field, latitude, width, height, lon0, lat0, globe, low, high, land=None):
    """Inverse orthographic projection; interpolate on Gaussian latitudes across the dateline."""
    col, row = np.meshgrid(np.arange(width)+0.5, np.arange(height)+0.5)
    if globe:
        radius = 0.48*min(width, height)
        x, y = (col-width/2)/radius, (height/2-row)/radius
        visible = x*x + y*y <= 1
        z = np.sqrt(np.maximum(0, 1-x*x-y*y))
        lat = np.arcsin(np.clip(y*np.cos(lat0)+z*np.sin(lat0), -1, 1))
        lon = lon0 + np.arctan2(x, z*np.cos(lat0)-y*np.sin(lat0))
    else:
        visible = np.ones_like(row, dtype=bool)
        lat, lon = np.pi*(0.5-row/height), lon0+2*np.pi*(col/width-0.5)
    xlon = (lon % (2*np.pi)) * field.shape[1]/(2*np.pi)
    left = xlon.astype(int) % field.shape[1]
    right = (left + 1) % field.shape[1]
    fx = xlon-np.floor(xlon)
    ylat = np.interp(lat, latitude, np.arange(len(latitude)))
    below = ylat.astype(int)
    above = np.minimum(below+1, len(latitude)-1)
    fy = ylat - below
    value = ((1-fy)*((1-fx)*field[below,left]+fx*field[below,right])
             + fy*((1-fx)*field[above,left]+fx*field[above,right]))
    color = np.clip((value-low)/(high-low), 0, 1) * (len(COLORS)-1)
    rgb = np.stack([np.interp(color, np.arange(len(COLORS)), channel) for channel in COLORS.T], axis=-1)
    if land is not None:
        # Boundaries use the very same projected grid as the field. Display
        # the 50% contour of interpolated model land flags and 30° graticules.
        cover = ((1-fy)*((1-fx)*land[below,left]+fx*land[below,right])
                 + fy*((1-fx)*land[above,left]+fx*land[above,right])) >= .5
        def edges(cells):
            line = np.zeros_like(visible)
            line[:,1:] |= (cells[:,1:] != cells[:,:-1]) & visible[:,:-1]
            line[1:,:] |= (cells[1:,:] != cells[:-1,:]) & visible[:-1,:]
            return line & visible
        graticules = edges(np.floor(lat/(np.pi/6))) | edges(np.floor((lon % (2*np.pi))/(np.pi/6)))
        rgb[graticules] *= .87
        rgb[edges(cover)] *= .63
    rgb[~visible] = [18, 30, 45]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


class MapView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 230)
        self.frame = None
        self.variable = next(iter(VARIABLES))
        self.level = 0
        self.globe = True
        self.lon, self.lat = 1.70, 0.35
        self.previous_point = None

    def mousePressEvent(self, event):
        self.previous_point = event.position()

    def mouseReleaseEvent(self, event):
        self.previous_point = None

    def mouseMoveEvent(self, event):
        if self.previous_point is None:
            return
        delta = event.position()-self.previous_point
        self.previous_point = event.position()
        self.lon = (self.lon-delta.x()*0.008)%(2*np.pi)
        self.lat = np.clip(self.lat+delta.y()*0.008, -np.pi/2, np.pi/2)
        self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(18, 30, 45))
        if self.frame is None:
            return
        name, lo, hi = VARIABLES[self.variable]
        field = self.frame[name]
        if field.ndim == 3:
            field = field[self.level]
        # Cap raster size while the window is resized or dragged.
        scale = min(1, 720/max(self.width(), self.height()))
        w, h = max(1,int(self.width()*scale)), max(1,int(self.height()*scale))
        rgb = render(field, self.frame["latitude"], w, h, self.lon, self.lat, self.globe, lo, hi,
                     land=self.frame["land"])
        painter.drawImage(self.rect(), QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888))
        left, bottom = 12, self.height()-14
        for i, c in enumerate(COLORS):
            painter.fillRect(left+i*18, bottom-5, 18, 5, QColor(*map(int,c)))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(left, bottom-10, str(lo))
        painter.drawText(left+90, bottom-10, str(hi))


class Integrator(QThread):
    snapshot = Signal(object)
    failed = Signal(str)

    def __init__(self, model, state, count, parent=None):
        super().__init__(parent)
        self.model, self.state, self.count = model, state, count

    def run(self):
        try:
            stride = max(1, int(np.ceil(self.count/64)))
            scenario = self.state.experiment or {}
            origin_step = scenario.get("origin_step", 0)
            forcing = Forcing(scenario.get("name", "control"), self.model.co2,
                              self.model.clock.date(origin_step*self.model.dt),
                              scenario.get("series"), origin_step=origin_step)
            last_snapshot = self.state.steps
            for i in range(self.count):
                if self.isInterruptionRequested():
                    break
                date = self.model.clock.date((self.state.steps + 0.5)*self.model.dt)
                self.state, _ = self.model.advance(self.state, co2=forcing(date))
                if (i+1)%stride == 0 or i+1 == self.count:
                    self.snapshot.emit(frame_of(self.model, self.state))
                    last_snapshot = self.state.steps
            if self.state.steps != last_snapshot:
                self.snapshot.emit(frame_of(self.model, self.state))
        except Exception as exc:
            self.failed.emit(str(exc))


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Learning GCM · 全球环流")
        self.resize(880, 580)
        self.model = ClimateModel()
        self.state = self.model.initial()
        self.worker = None
        self.frames = []
        self.map = MapView()
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.run_button = QPushButton("积分")
        self.stop_button = QPushButton("停止")
        self.open_button = QPushButton("打开存档")
        self.duration = QSpinBox()
        self.duration.setRange(1, 30)
        self.duration.setSuffix(" 天")
        self.variable = QComboBox()
        self.variable.addItems(VARIABLES)
        self.level = QComboBox()
        self.projection = QComboBox()
        self.projection.addItems(["球面", "经纬图"])
        for item in (self.open_button,self.duration,self.run_button,self.stop_button,self.variable,self.level,self.projection):
            bar.addWidget(item)
        layout.addWidget(self.map, stretch=1)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.status = QLabel()
        layout.addWidget(self.timeline)
        layout.addWidget(self.status)
        self.stop_button.setEnabled(False)
        self.timeline.valueChanged.connect(self.show_frame)
        self.variable.currentTextChanged.connect(self.show_frame)
        self.level.currentIndexChanged.connect(self.show_frame)
        self.projection.currentIndexChanged.connect(self.show_frame)
        self.run_button.clicked.connect(self.start_run)
        self.stop_button.clicked.connect(self.stop_run)
        self.open_button.clicked.connect(self.open_restart)
        self.reset_frames()

    def reset_frames(self):
        self.frames.clear()
        self.level.clear()
        self.level.addItems([f"σ = {v:.3f}" for v in self.model.core.sigma])
        self.level.setCurrentIndex(len(self.model.core.sigma)-1)
        self.add_frame(frame_of(self.model,self.state))

    def add_frame(self, frame):
        self.frames.append(frame)
        self.timeline.setRange(0, len(self.frames)-1)
        self.timeline.setValue(len(self.frames)-1)
        self.show_frame()

    def show_frame(self, *_):
        if not self.frames:
            return
        frame = self.frames[self.timeline.value()]
        self.map.frame = frame
        self.map.variable = self.variable.currentText()
        self.map.level = max(self.level.currentIndex(), 0)
        self.map.globe = self.projection.currentIndex() == 0
        self.level.setEnabled(VARIABLES[self.map.variable][0] != "skin")
        self.status.setText(frame["date"] + "  UTC · T" + str(self.model.grid.truncation))
        self.map.update()

    def open_restart(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开耦合模式存档", "", "模式存档 (*.npz)")
        if path:
            try:
                self.model, self.state = ClimateModel.load(path)
                self.reset_frames()
            except (ValueError, OSError, KeyError) as exc:
                self.status.setText(str(exc))

    def stop_run(self):
        if self.worker is not None:
            self.worker.requestInterruption()

    def start_run(self):
        if self.worker is not None:
            return
        count = max(1,round(self.duration.value()*86400/self.model.dt))
        self.reset_frames()
        self.run_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.worker = Integrator(self.model, self.state, count, self)
        self.worker.snapshot.connect(self.add_frame)
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def finished(self):
        self.state = self.worker.state
        self.worker.deleteLater()
        self.worker = None
        self.run_button.setEnabled(True)
        self.open_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = Studio()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
