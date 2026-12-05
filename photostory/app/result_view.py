"""④ 결과 화면 (설계서 1절 ④, 2-3, 2-4).

- 큰 화면: 수정본(원본 비교 경계선·확대) 또는 아래 썸네일에서 고른 전송본·A4
- 아래 썸네일 줄: 수정본 · 전송본(규격마다) · A4 — 한눈에 보고, 누르면 큰 화면에
- 오른쪽: 규격 맞춤, 전문가 조정(접기/펴기: 부위별 강도, 고른 규격의 배치 미세 조정)
- 처리 기록은 경고만 짧게, 나머지는 [자세히]
"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from ..core.session import Session, Stroke
from ..core.specs import Spec
from .style import px
from .widgets.common import BrushImageView, FineSlider, ImageView, StrengthPanel

GREEN, ORANGE = "#2e7d32", "#e65100"
C_CROWN, C_CHIN, C_CENTER, C_EYE = QColor(0, 160, 255), QColor(255, 60, 60), QColor(0, 200, 120), QColor(255, 170, 0)
C_GUIDE_SOFT, C_TEMPLATE_V = QColor(255, 170, 0, 140), QColor(200, 0, 160)

# 처리 기록 중 직원이 알아야 할 것 (못 찾음·건너뜀·추정 등)
WARN_WORDS = ("못", "실패", "건너뜀", "추정", "추측", "넘쳐", "만 들어감", "없어", "너무 커서", "한도")
MAX_WARNS = 3
BRUSH_SIZES = (("작게", 0.006), ("보통", 0.012), ("크게", 0.024))
RETOUCHED, A4 = "__retouched__", "__a4__"


def is_warning(note: str) -> bool:
    return any(w in note for w in WARN_WORDS)


def short_warning(note: str) -> str:
    """괄호 속 수치·설명은 빼고, 여러 규격이 쉼표로 이어지면 경고인 부분만 남긴다."""
    parts = [x.strip() for x in re.sub(r"\s*\([^)]*\)", "", note).split(", ")]
    keep = [x for x in parts if is_warning(x)] or parts
    return ", ".join(keep)


class PlacementPanel(QWidget):
    """증명사진 배치 미세 조정 (설계서 2-4). 규격마다 따로, 아래 썸네일에서 고른 규격을 조정한다."""
    changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session: Session | None = None
        self.spec: Spec | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.which = QLabel("")
        self.which.setObjectName("sub")
        self.which.setWordWrap(True)
        lay.addWidget(self.which)
        self.size = FineSlider("얼굴 크기", 0, -10, 10, ticks=[0], fmt=lambda v: f"{v:+d}%" if v else "0%")
        self.shift = FineSlider("위아래", 0, -50, 50, ticks=[0], fmt=self._shift_text)   # 사진 높이의 0.1% 단위
        self.chin = FineSlider("턱 위치", 0, 0, 100, ticks=[0, 100], fmt=lambda v: "", ends=("위", "아래"))
        self.size.setToolTip("규격 맞춤 크기보다 얼굴을 키우거나 줄입니다")
        self.shift.setToolTip("얼굴을 위나 아래로 옮깁니다 (전송본 기준 mm)")
        self.chin.setToolTip("턱을 턱 최소선(위)과 최대선(아래) 사이 어디에 둘지. 머리 볼륨이 크면 아래 쪽")
        for s in (self.size, self.shift, self.chin):
            lay.addWidget(s)
            s.valueChanged.connect(lambda _v: self._save(False))
            s.committed.connect(lambda _v: self._save(True))
        self.setEnabled(False)

    def _shift_text(self, v: int) -> str:
        h_mm = (self.spec.size_cm[1] if self.spec else 4.0) * 10
        mm = v / 1000 * h_mm
        if abs(mm) < 0.05:
            return "0mm"
        return f"{'아래로' if mm > 0 else '위로'} {abs(mm):.1f}mm"

    def bind(self, session: Session) -> None:
        self.session = session
        self.set_spec(None)

    def set_spec(self, spec: Spec | None) -> None:
        self.spec = spec
        self.setEnabled(spec is not None)
        self.which.setText(f"조정 중: <b>{spec.name}</b>" if spec else "아래 썸네일에서 규격을 고르세요")
        self._load()

    def _load(self) -> None:
        if not self.session or not self.spec:
            for s in (self.size, self.shift, self.chin):
                s.setValue(s.default)
            return
        pl = self.session.placement(self.spec.id)
        self.size.setValue(round(pl.scale * 100))
        self.shift.setValue(round(pl.shift * 1000))
        self.chin.setValue(round(pl.chin_bias * 100))

    def _save(self, final: bool) -> None:
        if not self.session or not self.spec:
            return
        pl = self.session.placement(self.spec.id)
        pl.scale = self.size.value() / 100
        pl.shift = self.shift.value() / 1000
        pl.chin_bias = self.chin.value() / 100
        self.changed.emit(final)


class Thumb(QFrame):
    """아래 썸네일 줄의 칸 하나. 누르면 큰 화면에 보인다."""
    clicked = Signal(str)

    def __init__(self, key: str, caption: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("thumb")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        self.view = ImageView("")
        self.view.setMinimumSize(px(80), px(90))
        self.view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.caption = QLabel(caption)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.caption)
        self.name = caption

    def set_selected(self, on: bool) -> None:
        self.setProperty("selected", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_check(self, ok: bool | None) -> None:
        if ok is None:
            self.caption.setText(self.name)
        else:
            mark, color = ("✔", GREEN) if ok else ("⚠", ORANGE)
            self.caption.setText(f"<span style='color:{color}'>{mark}</span> {self.name}")

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)


class ResultView(QWidget):
    params_changed = Signal(bool)    # True = 손을 뗌 (원본 해상도까지)
    export_clicked = Signal()
    next_customer = Signal()
    back_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session: Session | None = None
        self.specs: list[Spec] = []
        self._last = None
        self._images: dict[str, object] = {}
        self._checks: dict = {}
        self._sel = RETOUCHED
        self._saved_folder: Path | None = None
        self._export_state = "idle"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(px(16), px(8), px(16), px(12))
        top = QHBoxLayout()
        self.title = QLabel("④ 결과")
        self.title.setObjectName("title")
        self.guides_cb = QCheckBox("안내선")
        self.guides_cb.setToolTip("정수리·턱·중심선")
        self.guides_cb.toggled.connect(lambda c: (self.template_cb.setEnabled(c), self._draw_guides()))
        self.template_cb = QCheckBox("템플릿 선")
        self.template_cb.setToolTip("가이드 §5 측정 템플릿 선 (여: A~K / 남: 1~12)")
        self.template_cb.setEnabled(False)
        self.template_cb.toggled.connect(lambda _c: self._draw_guides())
        hint = QLabel("휠: 확대 · 끌기: 이동 · 더블클릭: 원래 크기 · 스페이스바: 원본 보기")
        hint.setObjectName("sub")
        top.addWidget(self.title)
        top.addSpacing(16)
        top.addWidget(hint)
        top.addStretch()
        top.addWidget(self.guides_cb)
        top.addWidget(self.template_cb)
        outer.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(px(16))
        left = QVBoxLayout()

        # 큰 화면 + 진행 표시(겹쳐 그림)
        self.main_stack = QStackedWidget()
        self.ret_view = BrushImageView("수정본")
        self.ret_view.stroke_done.connect(self._on_stroke)
        self.big_view = ImageView("")
        self.big_view.zoomable = True
        self.main_stack.addWidget(self.ret_view)
        self.main_stack.addWidget(self.big_view)
        stage = QWidget()
        sg = QGridLayout(stage)
        sg.setContentsMargins(0, 0, 0, 0)
        sg.addWidget(self.main_stack, 0, 0)
        self.busy = QLabel("")
        self.busy.setObjectName("busy")
        self.busy.setVisible(False)
        sg.addWidget(self.busy, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self._spin_i = 0
        self._busy_text = ""
        self._spin = QTimer(self)
        self._spin.setInterval(150)
        self._spin.timeout.connect(self._tick)
        left.addWidget(stage, 1)
        self.tools = self._build_tools()
        left.addWidget(self.tools)

        # 썸네일 줄
        self.thumb_row = QHBoxLayout()
        self.thumb_row.setSpacing(6)
        tw = QWidget()
        tw.setLayout(self.thumb_row)
        tw.setFixedHeight(px(160))
        left.addWidget(tw)
        self.thumbs: dict[str, Thumb] = {}

        # 처리 기록: 경고만, 나머지는 [자세히]
        nrow = QHBoxLayout()
        self.warn = QLabel("")
        self.warn.setObjectName("warn")
        self.warn.setWordWrap(True)
        self.more_btn = QPushButton("자세히 ▸")
        self.more_btn.setObjectName("link")
        self.more_btn.setCheckable(True)
        self.more_btn.toggled.connect(self._toggle_notes)
        nrow.addWidget(self.warn, 1)
        nrow.addWidget(self.more_btn, 0, Qt.AlignmentFlag.AlignTop)
        left.addLayout(nrow)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setObjectName("sub")
        self.notes.setVisible(False)
        left.addWidget(self.notes)
        body.addLayout(left, 1)

        # 오른쪽: 규격 맞춤 + 전문가 조정
        side = QScrollArea()
        side.setWidgetResizable(True)
        side.setFixedWidth(px(400))
        side.setFrameShape(QFrame.Shape.NoFrame)
        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.setContentsMargins(0, 0, px(6), 0)
        sl.setSpacing(px(10))
        g0 = QGroupBox("규격 맞춤")
        g0l = QVBoxLayout(g0)
        self.fit = QLabel("")
        self.fit.setTextFormat(Qt.TextFormat.RichText)
        self.fit.setWordWrap(True)
        g0l.addWidget(self.fit)
        sl.addWidget(g0)
        self.expert_btn = QPushButton("전문가 조정 ▸")
        self.expert_btn.setObjectName("fold")
        self.expert_btn.setCheckable(True)
        self.expert_btn.toggled.connect(self.set_expert_open)
        sl.addWidget(self.expert_btn)
        self.expert = QWidget()
        el = QVBoxLayout(self.expert)
        el.setContentsMargins(0, 0, 0, 0)
        g1 = QGroupBox("부위별 강도")
        g1l = QVBoxLayout(g1)
        self.strength_panel: StrengthPanel | None = None
        self._strength_holder = g1l
        g2 = QGroupBox("증명사진 배치 미세 조정")
        g2l = QVBoxLayout(g2)
        self.placement = PlacementPanel()
        self.placement.changed.connect(self.params_changed)
        g2l.addWidget(self.placement)
        el.addWidget(g1)
        el.addWidget(g2)
        sl.addWidget(self.expert)
        sl.addStretch()
        side.setWidget(sw)
        body.addWidget(side)
        outer.addLayout(body, 1)

        # 저장 알림 (다시 조정하기 전까지 남아 있음)
        self.saved = QFrame()
        self.saved.setObjectName("saved")
        svl = QHBoxLayout(self.saved)
        self.saved_label = QLabel("")
        self.saved_label.setWordWrap(True)
        open_btn = QPushButton("폴더 열기")
        open_btn.clicked.connect(self._open_folder)
        svl.addWidget(self.saved_label, 1)
        svl.addWidget(open_btn)
        self.saved.setVisible(False)
        outer.addWidget(self.saved)

        btns = QHBoxLayout()
        back = QPushButton("← 사진 다시 고르기")
        back.clicked.connect(self.back_clicked)
        nxt = QPushButton("다음 손님")
        nxt.clicked.connect(self.next_customer)
        self.export_btn = QPushButton("출력")
        self.export_btn.setObjectName("primary")
        self.export_btn.setMinimumHeight(px(50))
        self.export_btn.setMinimumWidth(px(220))
        self.export_btn.clicked.connect(self.export_clicked)
        btns.addWidget(back)
        btns.addWidget(nxt)
        btns.addStretch()
        btns.addWidget(self.export_btn)
        outer.addLayout(btns)
        self.set_expert_open(False)

    # ---------------------------------------------------------------- 손질 도구
    def _build_tools(self) -> QWidget:
        """쌍꺼풀 기준 눈 (가이드 §5-3) · 안경 복원 붓 (v1.52 '안경수정')."""
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        self.crease_label = QLabel("쌍꺼풀 기준 눈")
        self.crease_box = QComboBox()
        for text, val in (("자동 (더 또렷한 눈)", "auto"), ("사진 왼쪽 눈", "왼눈"), ("사진 오른쪽 눈", "오른눈")):
            self.crease_box.addItem(text, val)
        self.crease_box.setToolTip("좌우 쌍꺼풀 높이가 다를 때 어느 눈에 맞출지 고릅니다")
        self.crease_box.currentIndexChanged.connect(self._on_crease)
        self.brush_cb = QCheckBox("안경 복원 붓")
        self.brush_cb.setToolTip("수정본에 칠합니다. 왼쪽 버튼 = 안경 쓴 사진에서 살리기 (못 붙은 테·힌지), "
                                 "오른쪽 버튼 = 원본으로 되돌리기 (딸려 온 머리카락 등)")
        self.brush_cb.toggled.connect(self._on_brush_toggle)
        self.size_btns = QWidget()
        sbl = QHBoxLayout(self.size_btns)
        sbl.setContentsMargins(0, 0, 0, 0)
        sbl.setSpacing(2)
        self._size_group = QButtonGroup(self)
        for text, r in BRUSH_SIZES:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(r == self.ret_view.radius)
            b.clicked.connect(lambda _=False, r=r: setattr(self.ret_view, "radius", r))
            self._size_group.addButton(b)
            sbl.addWidget(b)
        self.size_btns.setToolTip("붓 크기 (수정본 위에 원으로 보입니다)")
        self.swap_cb = QCheckBox("버튼 바꾸기")
        self.swap_cb.setToolTip("오른쪽 버튼이 없는 펜: 체크하면 왼쪽 버튼이 '원본으로 되돌리기'")
        self.swap_cb.toggled.connect(lambda c: setattr(self.ret_view, "swap_buttons", c))
        self.undo_btn = QPushButton("한 획 되돌리기")
        self.undo_btn.clicked.connect(self._undo_stroke)
        self.clear_btn = QPushButton("복원한 곳 모두 지우기")
        self.clear_btn.clicked.connect(self._clear_strokes)
        self.glasses_tools = [self.brush_cb, self.size_btns, self.swap_cb, self.undo_btn, self.clear_btn]
        for x in (self.crease_label, self.crease_box):
            row.addWidget(x)
        row.addSpacing(20)
        for x in self.glasses_tools:
            row.addWidget(x)
        row.addStretch()
        return w

    def _on_crease(self, _i: int) -> None:
        if self.session is None:
            return
        val = self.crease_box.currentData()
        if val != self.session.crease_ref:
            self.session.crease_ref = val
            self.params_changed.emit(True)

    def _on_brush_toggle(self, on: bool) -> None:
        if on:
            self.select(RETOUCHED)
            self.guides_cb.setChecked(False)
        self.ret_view.set_brush(on)

    def _on_stroke(self, mode: str, radius: float, pts: list) -> None:
        if self.session is None:
            return
        self.session.glasses_strokes.append(Stroke(mode, radius, list(pts)))
        self._update_tools()
        self.params_changed.emit(True)

    def _undo_stroke(self) -> None:
        if self.session and self.session.glasses_strokes:
            self.session.glasses_strokes.pop()
            self._update_tools()
            self.params_changed.emit(True)

    def _clear_strokes(self) -> None:
        if self.session and self.session.glasses_strokes:
            self.session.glasses_strokes.clear()
            self._update_tools()
            self.params_changed.emit(True)

    def _update_tools(self, crease=None) -> None:
        s = self.session
        glasses = bool(s and s.customer.glasses)
        for x in self.glasses_tools:
            x.setVisible(glasses)
        n = len(s.glasses_strokes) if s else 0
        self.undo_btn.setEnabled(n > 0)
        self.clear_btn.setEnabled(n > 0)
        if not glasses and self.brush_cb.isChecked():
            self.brush_cb.setChecked(False)
        if crease is not None:
            # 두 눈 모두 쌍꺼풀을 찾았을 때만 고를 필요가 있다
            both = all(crease.get(e) for e in ("왼눈", "오른눈"))
            self.crease_label.setVisible(both)
            self.crease_box.setVisible(both)

    # ---------------------------------------------------------------- 설정
    def set_expert_open(self, on: bool) -> None:
        self.expert_btn.blockSignals(True)
        self.expert_btn.setChecked(on)
        self.expert_btn.blockSignals(False)
        self.expert_btn.setText("전문가 조정 ▾" if on else "전문가 조정 ▸")
        self.expert.setVisible(on)

    def bind(self, session: Session, specs: list[Spec], expert: bool) -> None:
        self.session, self.specs = session, specs
        self.title.setText(f"④ 결과 — {session.customer.name}")
        self.set_expert_open(expert)
        if self.strength_panel is None:
            self.strength_panel = StrengthPanel(session.customer.strength)
            self.strength_panel.changed.connect(self.params_changed)
            self._strength_holder.addWidget(self.strength_panel)
        else:
            self.strength_panel.bind(session.customer.strength)
        self.placement.bind(session)
        for t in self.thumbs.values():
            t.setParent(None)
            t.deleteLater()
        self.thumbs = {}
        items = [(RETOUCHED, "수정본")] + [(s.id, s.name) for s in specs] + [(A4, "A4")]
        for key, cap in items:
            t = Thumb(key, cap)
            t.clicked.connect(self.select)
            self.thumb_row.addWidget(t, 1 if key != A4 else 2)
            self.thumbs[key] = t
        self._images = {}
        self._checks = {}
        self.ret_view.set_image(None)
        self.ret_view.set_original(None)
        self.ret_view.split = 0.5
        self.big_view.set_image(None)
        self.fit.clear()
        self.warn.clear()
        self.notes.clear()
        self._last = None
        self.crease_box.blockSignals(True)
        self.crease_box.setCurrentIndex(max(0, self.crease_box.findData(session.crease_ref)))
        self.crease_box.blockSignals(False)
        self.brush_cb.setChecked(False)
        self._update_tools(crease={})
        self.clear_saved()
        self.set_export_state("idle")
        self._sel = None
        self.select(RETOUCHED)
        self.placement.set_spec(specs[0] if specs else None)

    def select(self, key: str) -> None:
        """썸네일에서 고른 것을 큰 화면에 보인다. 전송본을 고르면 배치 조정 대상도 그 규격으로."""
        if key == self._sel and key in self.thumbs:
            return
        if key != RETOUCHED and self.brush_cb.isChecked():
            self.brush_cb.setChecked(False)
        self._sel = key
        for k, t in self.thumbs.items():
            t.set_selected(k == key)
        if key == RETOUCHED:
            self.main_stack.setCurrentWidget(self.ret_view)
        else:
            self.big_view.set_image(self._images.get(key))
            self.main_stack.setCurrentWidget(self.big_view)
            spec = self._spec(key)
            if spec is not None and spec is not self.placement.spec:
                self.placement.set_spec(spec)
        self.tools.setVisible(key == RETOUCHED)
        self._draw_guides()

    def _spec(self, sid: str) -> Spec | None:
        return next((s for s in self.specs if s.id == sid), None)

    # ---------------------------------------------------------------- 진행·출력 상태
    def set_busy(self, text: str) -> None:
        self._busy_text = text
        self.busy.setVisible(bool(text))
        if text:
            self._tick()
            self._spin.start()
        else:
            self._spin.stop()

    def _tick(self) -> None:
        self._spin_i = (self._spin_i + 1) % 4
        self.busy.setText(f"{'◐◓◑◒'[self._spin_i]}  {self._busy_text}")

    def set_export_state(self, state: str) -> None:
        """idle: [출력] / pending: 원본 해상도 계산을 기다림 / done: 저장함."""
        self._export_state = state
        self.export_btn.setEnabled(state != "pending")
        self.export_btn.setText({"idle": "출력", "pending": "⏳ 계산 끝나면 저장…",
                                 "done": "✔ 출력 완료"}[state])

    def show_saved(self, folder: Path, names: list[str]) -> None:
        self._saved_folder = folder
        self.saved_label.setText(f"✔ {len(names)}개 파일 저장됨 — {folder}\n" + ", ".join(names))
        self.saved.setVisible(True)
        self.set_export_state("done")

    def clear_saved(self) -> None:
        self.saved.setVisible(False)
        if self._export_state == "done":
            self.set_export_state("idle")

    def _open_folder(self) -> None:
        if self._saved_folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._saved_folder)))

    def set_original(self, rgb) -> None:
        self.ret_view.set_original(rgb)

    # ---------------------------------------------------------------- 결과 표시
    def show_result(self, frame, full: bool) -> None:
        out = frame.outputs
        if not full:  # 수정본은 미리보기 해상도로 보여 준다 (원본 해상도는 출력에만 씀)
            self.ret_view.set_image(out.get("retouched"))
            self._images[RETOUCHED] = out.get("retouched")
            self._last = frame
        for sid, img in out.get("transfers", {}).items():
            self._images[sid] = img
        if "a4" in out:
            self._images[A4] = out["a4"]
        for k, t in self.thumbs.items():
            t.view.set_image(self._images.get(k))
        if self._sel not in (RETOUCHED, None):
            self.big_view.set_image(self._images.get(self._sel))
        self._show_fit(out.get("transfer_checks", {}))
        if "crease" in out:
            self._update_tools(crease=out["crease"])
        notes = list(frame.notes)
        warns = [short_warning(n) for n in notes if is_warning(n)]
        more = f"\n그 밖에 {len(warns) - MAX_WARNS}개는 [자세히]" if len(warns) > MAX_WARNS else ""
        self.warn.setText("\n".join(f"⚠ {n}" for n in warns[:MAX_WARNS]) + more)
        self.warn.setVisible(bool(warns))
        self.notes.setText("\n".join(notes))
        self.more_btn.setVisible(bool(notes))
        self._draw_guides()

    def _toggle_notes(self, on: bool) -> None:
        self.more_btn.setText("자세히 ▾" if on else "자세히 ▸")
        self.notes.setVisible(on)

    def _show_fit(self, checks) -> None:
        parts = []
        for s in self.specs:
            c = checks.get(s.id)
            t = self.thumbs.get(s.id)
            if t:
                t.set_check(None if c is None else c.ok)
            if c is None:
                continue
            color, mark = (GREEN, "✔") if c.ok else (ORANGE, "⚠")
            parts.append(f"<span style='color:{color}'>{mark} <b>{s.name}</b><br>"
                         f"&nbsp;&nbsp;&nbsp;턱끝~정수리 {c.head_cm:.2f}cm (목표 {s.head_cm:g}cm)</span>")
        self.fit.setText("<br>".join(parts) if parts else "계산 중…")

    def _draw_guides(self) -> None:
        on = self.guides_cb.isChecked()
        f = self._last
        self.ret_view.set_guides()
        self.big_view.set_guides()
        if not on or f is None or "guides" not in f.outputs:
            return
        if self._sel == RETOUCHED:
            g = f.outputs["guides"]
            h = [(g["crown_y"], C_CROWN, "정수리"), (g["chin_y"], C_CHIN, "턱")]
            v = [(g["center_x"], C_CENTER, "")]
            t = f.outputs.get("template")
            if t is not None and self.template_cb.isChecked():
                # 가이드 §5 템플릿 (여: A~K·색 이름 / 남: 1~12·A~F). 사진에서 다시 찾은 선은 진하게
                h += [(l.pos, C_EYE if l.basis == "영상" else C_GUIDE_SOFT, l.id) for l in t.h]
                for l in t.v:
                    if l.id in ("중심", "A"):
                        continue
                    # 좌우 한 쌍은 이름을 왼쪽 선에만
                    v += [(x, C_TEMPLATE_V, l.id if i == 0 else "") for i, x in enumerate(sorted(t.v_x(l)))]
            self.ret_view.set_guides(h=h, v=v)
            return
        s = self._spec(self._sel)
        if s is not None:
            self.big_view.set_guides(h=[(s.crown_line, C_CROWN, "정수리"), (s.chin_min_line, C_CHIN, "턱 최소"),
                                        (s.chin_max_line, C_CHIN, "턱 최대")],
                                     v=[(s.center_x, C_CENTER, "")])
