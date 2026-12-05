"""공용 위젯: 이미지 표시, 강도 슬라이더, 부위별 강도 판."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
                               QSpinBox, QWidget)

from ...core.session import LEVELS, PARTS, Strength
from ..style import px


def to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ImageView(QWidget):
    """비율을 지키며 칸에 맞춰 그린다. 안내선(가로·세로 선)을 겹쳐 그릴 수 있다.

    zoomable이면 휠 = 확대(커서 기준), 가운데 버튼(또는 left_pans일 때 왼쪽 버튼) 끌기 = 이동,
    더블클릭 = 원래 크기.
    """

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._pix: QPixmap | None = None
        self._img_size = (0, 0)
        self._hlines: list[tuple[float, QColor, str]] = []
        self._vlines: list[tuple[float, QColor, str]] = []
        self.placeholder = placeholder
        self.zoomable = False
        self.left_pans = True
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._drag: QPointF | None = None
        self.setMinimumSize(px(120), px(120))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, rgb: np.ndarray | None) -> None:
        if rgb is None:
            self._pix = None
            self._img_size = (0, 0)
            self.reset_zoom()
        else:
            size = (rgb.shape[1], rgb.shape[0])
            if size != self._img_size:
                self.reset_zoom()
            self._pix = QPixmap.fromImage(to_qimage(rgb))
            self._img_size = size
        self.update()

    def set_guides(self, h: list[tuple[float, QColor, str]] | None = None,
                   v: list[tuple[float, QColor, str]] | None = None) -> None:
        """이미지 px 좌표 기준 가로선(y)·세로선(x)."""
        self._hlines, self._vlines = h or [], v or []
        self.update()

    # ---- 확대·이동
    def reset_zoom(self) -> None:
        self._zoom, self._pan = 1.0, QPointF(0, 0)
        self.update()

    def _fit(self) -> QRectF:
        w, h = self._img_size
        if not w:
            return QRectF()
        s = min(self.width() / w, self.height() / h)
        tw, th = w * s, h * s
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    def _target(self) -> QRectF:
        f = self._fit()
        if f.isEmpty() or self._zoom == 1.0:
            return f
        c = f.center() + self._pan
        tw, th = f.width() * self._zoom, f.height() * self._zoom
        return QRectF(c.x() - tw / 2, c.y() - th / 2, tw, th)

    def wheelEvent(self, e):
        if not self.zoomable or self._pix is None:
            return super().wheelEvent(e)
        f, r = self._fit(), self._target()
        pos = e.position()
        nx, ny = (pos.x() - r.left()) / r.width(), (pos.y() - r.top()) / r.height()
        z = self._zoom * (1.25 if e.angleDelta().y() > 0 else 0.8)
        self._zoom = min(8.0, max(1.0, z))
        if self._zoom == 1.0:
            self._pan = QPointF(0, 0)
        else:
            tw, th = f.width() * self._zoom, f.height() * self._zoom
            # 커서 밑의 점이 그대로 있도록 가운데를 옮긴다
            cx, cy = pos.x() - nx * tw + tw / 2, pos.y() - ny * th + th / 2
            self._pan = QPointF(cx, cy) - f.center()
        self.update()

    def _pan_button(self, b) -> bool:
        return self.zoomable and (b == Qt.MouseButton.MiddleButton
                                  or (b == Qt.MouseButton.LeftButton and self.left_pans and self._zoom > 1.0))

    def mousePressEvent(self, e):
        if self._pan_button(e.button()):
            self._drag = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self._pan += e.position() - self._drag
            self._drag = e.position()
            self.update()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.zoomable:
            self.reset_zoom()
            return
        super().mouseDoubleClickEvent(e)

    # ---- 그리기
    def _paint_under_guides(self, p: QPainter, r: QRectF) -> None:
        """하위 클래스가 사진과 안내선 사이에 그릴 것 (비교용 원본 등)."""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._pix is None:
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.placeholder)
            return
        r = self._target()
        p.drawPixmap(r, self._pix, QRectF(self._pix.rect()))
        self._paint_under_guides(p, r)
        self._paint_guides(p, r)

    def _paint_guides(self, p: QPainter, r: QRectF) -> None:
        s = r.width() / self._img_size[0]
        fm = p.fontMetrics()
        th = fm.height()
        for y, c, _l in self._hlines:
            p.setPen(QPen(c, 1))
            yy = r.top() + y * s
            p.drawLine(int(r.left()), int(yy), int(r.right()), int(yy))
        for x, c, _l in self._vlines:
            p.setPen(QPen(c, 1))
            xx = r.left() + x * s
            p.drawLine(int(xx), int(r.top()), int(xx), int(r.bottom()))
        # 이름: 가로선은 사진 왼쪽 여백에, 겹치지 않게 아래로 밀어서 쌓는다
        labels = sorted((r.top() + y * s, c, l) for y, c, l in self._hlines if l)
        last = -1e9
        outside = r.left() >= 48
        for yy, c, l in labels:
            ty = max(yy + th / 2 - 2, last + th)
            last = ty
            p.setPen(c)
            if outside:
                w = fm.horizontalAdvance(l)
                p.drawText(int(r.left() - w - 6), int(ty), l)
                if abs(ty - (yy + th / 2 - 2)) > 1:   # 밀려 내려간 이름은 선과 이어 준다
                    p.drawLine(int(r.left() - 4), int(ty - th / 2 + 2), int(r.left()), int(yy))
            else:
                p.drawText(int(r.left()) + 4, int(ty), l)
        # 세로선 이름: 사진 아래, 겹치면 다음 줄로
        rows: list[float] = []
        below = self.height() - r.bottom() >= th * 2
        for xx, c, l in sorted((r.left() + x * s, c, l) for x, c, l in self._vlines if l):
            w = fm.horizontalAdvance(l)
            x0 = xx - w / 2
            row = next((i for i, end in enumerate(rows) if x0 > end + 3), None)
            if row is None:
                row = len(rows)
                rows.append(0)
            rows[row] = x0 + w
            base = r.bottom() + th * (row + 1) if below else r.bottom() - 4 - th * row
            p.setPen(c)
            p.drawText(int(x0), int(base), l)


class BrushImageView(ImageView):
    """수정본 칸: 원본 비교 + 칠하기 (안경 복원 붓).

    - 비교: 원본을 주면 세로 경계선 왼쪽은 원본, 오른쪽은 수정본. 경계선을 끌어 옮긴다.
      스페이스바를 누르고 있는 동안은 원본 전체.
    - 붓: 왼쪽 버튼 = "glasses", 오른쪽 버튼 = "original". 붓을 켜면 비교는 잠시 끈다.
    획은 이미지 크기 대비 비율 좌표로 내보낸다 (미리보기·원본 해상도가 같은 곳을 칠하도록).
    radius도 이미지 폭 대비 비율이다.
    """
    stroke_done = Signal(str, float, list)   # mode, radius, [(x, y)]
    COLORS = {"glasses": QColor(0, 150, 255, 90), "original": QColor(255, 80, 0, 90)}

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(placeholder, parent)
        self.zoomable = True
        self.brush_on = False
        self.radius = 0.012
        self.swap_buttons = False          # 오른쪽 버튼이 없는 펜용 (v1.52 Alt+Y)
        self._mode: str | None = None
        self._pts: list[tuple[float, float]] = []
        self._hover: QPointF | None = None
        self._orig: QPixmap | None = None
        self.split = 0.5                   # 비교 경계 (사진 폭 대비)
        self._split_drag = False
        self.show_original = False         # 스페이스바
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_original(self, rgb: np.ndarray | None) -> None:
        self._orig = None if rgb is None else QPixmap.fromImage(to_qimage(rgb))
        self.update()

    @property
    def comparing(self) -> bool:
        return self._orig is not None and self._pix is not None and not self.brush_on

    def set_brush(self, on: bool) -> None:
        self.brush_on = on
        self.left_pans = not on
        self._mode, self._pts = None, []
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self.update()

    def _to_img(self, pos) -> tuple[float, float] | None:
        r = self._target()
        if r.isEmpty():
            return None
        x, y = (pos.x() - r.left()) / r.width(), (pos.y() - r.top()) / r.height()
        return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    def _split_x(self) -> float:
        r = self._target()
        return r.left() + self.split * r.width()

    def _near_split(self, pos) -> bool:
        return self.comparing and abs(pos.x() - self._split_x()) <= px(10)

    def enterEvent(self, e):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        super().enterEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and self._orig is not None:
            if not e.isAutoRepeat():
                self.show_original = True
                self.update()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self.show_original = False
            self.update()
            return
        super().keyReleaseEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._near_split(e.position()):
            self._split_drag = True
            return
        if not self.brush_on or self._pix is None or e.button() == Qt.MouseButton.MiddleButton:
            return super().mousePressEvent(e)
        b = e.button()
        if b not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        left = (b == Qt.MouseButton.LeftButton) != self.swap_buttons
        self._mode = "glasses" if left else "original"
        q = self._to_img(e.position())
        self._pts = [q] if q else []
        self.update()

    def mouseMoveEvent(self, e):
        if self._split_drag:
            r = self._target()
            self.split = min(1.0, max(0.0, (e.position().x() - r.left()) / r.width()))
            self.update()
            return
        if not self.brush_on and self._drag is None:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._near_split(e.position())
                           else Qt.CursorShape.OpenHandCursor if self._zoom > 1.0 else Qt.CursorShape.ArrowCursor)
        self._hover = e.position() if self.brush_on else None
        if self._mode is not None:
            q = self._to_img(e.position())
            if q and (not self._pts or q != self._pts[-1]):
                self._pts.append(q)
        if self.brush_on:
            self.update()
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._split_drag:
            self._split_drag = False
            return
        if self._mode is not None:
            mode, pts = self._mode, self._pts
            self._mode, self._pts = None, []
            if pts:
                self.stroke_done.emit(mode, self.radius, pts)
            self.update()
            return
        super().mouseReleaseEvent(e)

    def leaveEvent(self, e):
        self._hover = None
        self.show_original = False
        self.update()
        super().leaveEvent(e)

    def contextMenuEvent(self, e):
        if not self.brush_on:
            super().contextMenuEvent(e)

    def _paint_under_guides(self, p: QPainter, r: QRectF) -> None:
        if self._orig is None:
            return
        src = QRectF(self._orig.rect())
        if self.show_original:
            p.fillRect(r, QColor(255, 255, 255))
            p.drawPixmap(r, self._orig, src)
        elif self.comparing:
            x = self._split_x()
            p.save()
            p.setClipRect(QRectF(r.left(), r.top(), max(0.0, x - r.left()), r.height()))
            p.fillRect(r, QColor(255, 255, 255))
            p.drawPixmap(r, self._orig, src)
            p.restore()

    def paintEvent(self, e):
        super().paintEvent(e)
        if self._pix is None:
            return
        r = self._target()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_original:
            self._tag(p, QPointF(r.left() + 8, r.top() + 8), "원본 (스페이스바)")
        elif self.comparing:
            x = self._split_x()
            p.setPen(QPen(QColor(255, 255, 255), 3))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QPen(QColor(31, 111, 235), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            cy = r.center().y()
            p.setBrush(QColor(31, 111, 235))
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawEllipse(QPointF(x, cy), px(11), px(11))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRectF(x - px(11), cy - px(11), px(22), px(22)), Qt.AlignmentFlag.AlignCenter, "⇔")
            if self.split > 0.12:
                self._tag(p, QPointF(max(r.left(), 0) + 8, max(r.top(), 0) + 8), "원본")
            if self.split < 0.88:
                self._tag(p, QPointF(min(r.right(), self.width()) - 8, max(r.top(), 0) + 8), "수정본", right=True)
        if not self.brush_on:
            return
        rad = self.radius * r.width()
        if self._mode is not None and self._pts:
            c = self.COLORS[self._mode]
            pts = [QPointF(r.left() + x * r.width(), r.top() + y * r.height()) for x, y in self._pts]
            if len(pts) == 1:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c)
                p.drawEllipse(pts[0], rad, rad)
            else:
                p.setPen(QPen(c, 2 * rad, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                for a, b in zip(pts, pts[1:]):
                    p.drawLine(a, b)
        if self._hover is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255), 1))
            p.drawEllipse(self._hover, rad, rad)
            p.setPen(QPen(QColor(0, 0, 0), 1, Qt.PenStyle.DotLine))
            p.drawEllipse(self._hover, rad, rad)

    @staticmethod
    def _tag(p: QPainter, at: QPointF, text: str, right: bool = False) -> None:
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 12, fm.height() + 4
        x = at.x() - w if right else at.x()
        box = QRectF(x, at.y(), w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 140))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QColor(255, 255, 255))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class FineSlider(QWidget):
    """0~200% 미세 슬라이더 (설계서 2-3, v1.52 조작 방식).

    더블클릭 = 기본값, 방향키 = 1%, Shift+방향키 = 5%, 숫자 직접 입력.
    fmt를 주면 숫자 칸 대신 fmt(값) 글자를 보여 준다. ends를 주면 슬라이더 양 끝에 글자를 붙인다.
    valueChanged는 움직이는 동안, committed는 손을 뗐을 때(또는 숫자 입력·키 조작 후) 나온다.
    """
    valueChanged = Signal(int)
    committed = Signal(int)

    def __init__(self, label: str, default: int = 100, lo: int = 0, hi: int = 200, ticks=None,
                 fmt=None, ends: tuple[str, str] | None = None, parent=None):
        super().__init__(parent)
        self.fmt = fmt
        self.default = default
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.name = QLabel(label)
        self.name.setMinimumWidth(px(70))
        self.slider = _Slider(Qt.Orientation.Horizontal)
        self.slider.setRange(lo, hi)
        self.slider.setValue(default)
        self.slider.ticks = ticks or [int(v * 100) for v in LEVELS.values()]
        self.spin = QSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSuffix("%")
        self.spin.setValue(default)
        self.spin.setKeyboardTracking(False)
        lay.addWidget(self.name)
        if ends:
            lay.addWidget(QLabel(ends[0]))
        lay.addWidget(self.slider, 1)
        if ends:
            lay.addWidget(QLabel(ends[1]))
        lay.addWidget(self.spin)
        self.text = QLabel("")
        self.text.setMinimumWidth(px(64))
        self.text.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.text)
        self.spin.setVisible(fmt is None)
        self.text.setVisible(fmt is not None)
        self.valueChanged.connect(self._show_text)
        self._show_text(default)
        self.slider.valueChanged.connect(self._from_slider)
        self.slider.sliderReleased.connect(lambda: self.committed.emit(self.value()))
        self.slider.keyCommitted.connect(lambda: self.committed.emit(self.value()))
        self.slider.doubleClicked.connect(self.reset)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> int:
        return self.slider.value()

    def _show_text(self, v: int) -> None:
        if self.fmt is not None:
            self.text.setText(self.fmt(v))

    def setValue(self, v: int, emit: bool = False) -> None:
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setValue(v)
        self.spin.setValue(v)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        self._show_text(v)
        if emit:
            self.valueChanged.emit(v)
            self.committed.emit(v)

    def reset(self) -> None:
        self.setValue(self.default, emit=True)

    def _from_slider(self, v: int) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(v)
        if not self.slider.isSliderDown() and not self.slider.keyboard_active:
            self.committed.emit(v)

    def _from_spin(self, v: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.valueChanged.emit(v)
        self.committed.emit(v)


class _Slider(QSlider):
    doubleClicked = Signal()
    keyCommitted = Signal()

    def __init__(self, *a):
        super().__init__(*a)
        self.ticks: list[int] = []
        self.keyboard_active = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def mouseDoubleClickEvent(self, e):
        self.doubleClicked.emit()

    def keyPressEvent(self, e):
        step = 5 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        k = e.key()
        if k in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            self.keyboard_active = True
            self.setValue(self.value() - step)
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            self.keyboard_active = True
            self.setValue(self.value() + step)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if self.keyboard_active and not e.isAutoRepeat():
            self.keyboard_active = False
            self.keyCommitted.emit()
        super().keyReleaseEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self.ticks:
            return
        p = QPainter(self)
        p.setPen(QPen(QColor(120, 120, 120), 1))
        span = self.maximum() - self.minimum()
        handle = px(14) + 4   # 손잡이 너비 (style.py) + 테두리
        for t in self.ticks:
            x = handle / 2 + (t - self.minimum()) / span * (self.width() - handle)
            p.drawLine(int(x), self.height() - 4, int(x), self.height())


class StrengthPanel(QWidget):
    """전문가 모드 부위별 강도 + [모두 약하게/기본/강하게]."""
    changed = Signal(bool)   # True = 손을 뗌(원본 해상도 계산), False = 움직이는 중(미리보기)

    def __init__(self, strength: Strength, parent=None):
        super().__init__(parent)
        self.strength = strength
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        for name in LEVELS:
            b = QPushButton(f"모두 {name}")
            b.clicked.connect(lambda _=False, n=name: self.set_all(n))
            row.addWidget(b)
        grid.addLayout(row, 0, 0)
        self.sliders: dict[str, FineSlider] = {}
        for i, (pid, label) in enumerate(PARTS.items(), start=1):
            s = FineSlider(label)
            s.setValue(round(strength.get(pid) * 100))
            s.valueChanged.connect(lambda v, p=pid: self._on(p, v, False))
            s.committed.connect(lambda v, p=pid: self._on(p, v, True))
            grid.addWidget(s, i, 0)
            self.sliders[pid] = s

    def bind(self, strength: Strength) -> None:
        self.strength = strength
        for pid, s in self.sliders.items():
            s.setValue(round(strength.get(pid) * 100))

    def set_all(self, level: str) -> None:
        self.strength.set_all(level)
        self.bind(self.strength)
        self.changed.emit(True)

    def _on(self, pid: str, v: int, final: bool) -> None:
        self.strength.set(pid, v / 100)
        self.changed.emit(final)
