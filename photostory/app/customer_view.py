"""① 손님 정보 (설계서 1-1).

- 용도는 큰 타일 버튼: 위 줄 자주 쓰는 규격, 아래 줄 비자·사용자 규격
- 성별·안경은 미리 골라 두지 않는다 (확인 없이 넘어가 틀린 기준으로 보정되는 일을 막음)
- 부위별 강도는 결과 화면에서만 조정한다 (사진을 보며 조정)
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget)

from ..core.session import LEVELS, Customer, Gender, Strength
from ..core.specs import Spec, SpecRegistry
from .style import px

MAIN_SPECS = ("half", "id_card", "passport", "toeic")   # 자주 쓰는 규격: 위 줄


class ChoiceButtons(QWidget):
    """큰 버튼 중 하나 고르기. 처음에는 아무것도 고르지 않은 상태일 수 있다."""
    changed = Signal(object)

    def __init__(self, items: list[tuple[str, object]], parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.group = QButtonGroup(self)
        self.buttons: dict[object, QPushButton] = {}
        for text, val in items:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setMinimumHeight(px(44))
            b.setObjectName("choice")
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[val] = b
            b.clicked.connect(lambda _=False, v=val: self.changed.emit(v))
        self.group.setExclusive(True)

    def value(self):
        return next((v for v, b in self.buttons.items() if b.isChecked()), None)

    def set_value(self, val) -> None:
        if val in self.buttons:
            self.buttons[val].setChecked(True)
            return
        self.group.setExclusive(False)
        for b in self.buttons.values():
            b.setChecked(False)
        self.group.setExclusive(True)


class LevelButtons(ChoiceButtons):
    """보정 강도: 약하게 / 기본 / 강하게. 부위별로 다르게 바뀐 상태면 아무것도 켜지 않는다."""

    def __init__(self, parent=None):
        super().__init__([(n, n) for n in LEVELS], parent)

    def set_level(self, level: str | None) -> None:
        self.set_value(level)


class SpecTile(QPushButton):
    def __init__(self, spec: Spec, short: str, big: bool, parent=None):
        super().__init__(parent)
        w, h = spec.size_cm
        sub = f"{w:g}×{h:g}cm" + ("" if spec.is_white else " · 색 배경")
        self.setText(f"{short}\n{sub}")
        self.setCheckable(True)
        self.setObjectName("tileBig" if big else "tile")
        self.setMinimumHeight(px(74) if big else px(56))
        self.setToolTip(f"{spec.name} ({w:g}×{h:g}cm, 배경 {spec.background})")
        self.spec_id = spec.id


class CustomerView(QWidget):
    next_clicked = Signal()

    def __init__(self, specs: SpecRegistry, parent=None):
        super().__init__(parent)
        self.specs = specs
        self.customer = Customer()
        self.tiles: dict[str, SpecTile] = {}

        # 넓은 모니터에서 버튼이 끝까지 늘어나지 않게 가운데 한 줄(최대 너비)에 모은다
        page = QHBoxLayout(self)
        page.setContentsMargins(px(24), px(12), px(24), px(16))
        col = QWidget()
        col.setMaximumWidth(px(1180))
        page.addStretch(1)
        page.addWidget(col, 100)
        page.addStretch(1)
        outer = QVBoxLayout(col)
        outer.setContentsMargins(0, px(12), 0, 0)
        title = QLabel("① 손님 정보")
        title.setObjectName("title")
        outer.addWidget(title)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setVerticalSpacing(px(18))
        form.setHorizontalSpacing(px(20))
        self.name = QLineEdit()
        self.name.setPlaceholderText("예: 홍길동")
        self.name.setMinimumHeight(px(40))
        self.name.setMaximumWidth(px(420))
        self.name.returnPressed.connect(self._next)
        self.name.textChanged.connect(self._update_next)
        form.addRow("이름", self.name)

        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        self.main_grid = QGridLayout()
        self.other_grid = QGridLayout()
        for g in (self.main_grid, self.other_grid):
            g.setSpacing(px(8))
        self.other_label = QLabel("비자·기타")
        self.other_label.setObjectName("sub")
        pl.addLayout(self.main_grid)
        pl.addWidget(self.other_label)
        pl.addLayout(self.other_grid)
        form.addRow("용도\n(여러 개)", pw)

        self.gender = ChoiceButtons([("여자", Gender.FEMALE), ("남자", Gender.MALE)])
        self.gender.changed.connect(lambda _v: self._update_next())
        form.addRow("성별", self.gender)
        self.glasses = ChoiceButtons([("안경 없음", False), ("안경 있음 (사진 2장)", True)])
        self.glasses.changed.connect(lambda _v: self._update_next())
        form.addRow("안경", self.glasses)

        self.levels = LevelButtons()
        self.levels.changed.connect(self._on_level)
        form.addRow("보정 강도", self.levels)
        outer.addLayout(form)
        outer.addSpacing(px(20))

        btns = QHBoxLayout()
        btns.addStretch()
        self.hint = QLabel("")
        self.hint.setObjectName("hint")
        btns.addWidget(self.hint)
        self.next_btn = QPushButton("다음 →")
        self.next_btn.setObjectName("primary")
        self.next_btn.setMinimumHeight(px(50))
        self.next_btn.setMinimumWidth(px(180))
        self.next_btn.clicked.connect(self._next)
        btns.addWidget(self.next_btn)
        outer.addLayout(btns)               # [다음]은 입력 칸 바로 아래 (화면 맨 아래 구석이 아니라)
        outer.addStretch(1)

    # ---- 바깥에서 호출
    def reset(self, default_strength: Strength, last_purposes: list[str]) -> None:
        self.customer = Customer(strength=default_strength.copy())
        self.name.clear()
        self.reload_specs(last_purposes)
        self.gender.set_value(None)
        self.glasses.set_value(None)
        self.levels.set_level(self.customer.strength.level)
        self._update_next()
        self.name.setFocus()

    def reload_specs(self, checked: list[str] | None = None) -> None:
        checked = set(checked if checked is not None else self.selected_purposes())
        for t in self.tiles.values():
            t.setParent(None)
            t.deleteLater()
        self.tiles = {}
        main = [s for s in self.specs.all() if s.id in MAIN_SPECS]
        other = [s for s in self.specs.all() if s.id not in MAIN_SPECS]
        for i, s in enumerate(main):
            self._add_tile(s, s.name, True, self.main_grid, divmod(i, 4))
        for i, s in enumerate(other):
            short = s.name[:-3] if s.name.endswith(" 비자") else s.name
            self._add_tile(s, short, False, self.other_grid, divmod(i, 5))
        self.other_label.setVisible(bool(other))
        self.set_purposes(checked)

    def _add_tile(self, spec: Spec, short: str, big: bool, grid: QGridLayout, rc) -> None:
        t = SpecTile(spec, short, big)
        t.toggled.connect(lambda _c: self._update_next())
        grid.addWidget(t, *rc)
        self.tiles[spec.id] = t

    def set_purposes(self, ids) -> None:
        ids = set(ids)
        for sid, t in self.tiles.items():
            t.setChecked(sid in ids)

    def selected_purposes(self) -> list[str]:
        return [sid for sid, t in self.tiles.items() if t.isChecked()]

    def collect(self) -> Customer:
        c = self.customer
        c.name = self.name.text().strip()
        c.purposes = self.selected_purposes()
        c.gender = self.gender.value() or Gender.FEMALE
        c.glasses = bool(self.glasses.value())
        return c

    def missing(self) -> list[str]:
        out = []
        if not self.name.text().strip():
            out.append("이름")
        if not self.selected_purposes():
            out.append("용도")
        if self.gender.value() is None:
            out.append("성별")
        if self.glasses.value() is None:
            out.append("안경")
        return out

    # ---- 내부
    def _update_next(self) -> None:
        m = self.missing()
        self.next_btn.setEnabled(not m)
        self.hint.setText(f"아직 정하지 않은 것: {', '.join(m)}" if m else "")

    def _on_level(self, level: str) -> None:
        self.customer.strength.set_all(level)

    def _next(self) -> None:
        if self.missing():
            self._update_next()
            return
        errs = self.collect().validate()
        if errs:
            self.hint.setText(" / ".join(errs))
            return
        self.next_clicked.emit()
