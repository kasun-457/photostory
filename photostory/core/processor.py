"""손님 한 명 처리 흐름을 화면과 분리해 묶는다 (화면은 이 객체만 호출한다).

session → RenderParams 변환, prepare 캐시(경로별), 미리보기/원본 render.
"""
from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

from ..models.hub import ModelHub
from ..steps import default_steps
from ..steps.background import background_rgb_for
from ..steps.learned import REPLACES
from .pipeline import Analysis, CancelToken, Pipeline, RenderParams, RenderResult
from .glasses import prepare_glasses
from .prepare import analyze
from .session import PARTS, Session
from .specs import Spec, SpecRegistry


class Processor:
    def __init__(self, hub: ModelHub, specs: SpecRegistry, font: Path | None = None):
        self.hub = hub
        self.specs = specs
        self.font = font
        self.pipeline = Pipeline(default_steps())
        for st in self.pipeline.steps:          # 모델을 쓰는 단계 (학습 보정)
            if hasattr(st, "attach"):
                st.attach(hub)
        self._analyses: dict[Path, Analysis] = {}
        self._events: dict[Path, threading.Event] = {}
        self._errors: dict[Path, Exception] = {}
        self._lock = threading.Lock()

    # ---------- 손님 바뀜
    def clear(self) -> None:
        with self._lock:
            self._analyses.clear()
            self._events.clear()
            self._errors.clear()
        self.pipeline.reset()

    # ---------- prepare (업로드하자마자 뒤에서 시작)
    def prepare(self, path: Path, token: CancelToken | None = None) -> Analysis:
        path = Path(path)
        with self._lock:
            if path in self._analyses:
                return self._analyses[path]
            ev = self._events.get(path)
            owner = ev is None
            if owner:
                ev = self._events[path] = threading.Event()
        if not owner:
            ev.wait()
            with self._lock:
                if path in self._errors:
                    raise self._errors[path]
                return self._analyses[path]
        try:
            a = analyze(path, self.hub, token)
            with self._lock:
                self._analyses[path] = a
            return a
        except Exception as e:
            with self._lock:
                self._errors[path] = e
                self._events.pop(path, None)
            raise
        finally:
            ev.set()

    def start(self, session: Session, token: CancelToken | None = None) -> None:
        assert session.original is not None
        a = self.prepare(session.original, token)
        # P5 안경 짝 정렬: 안경 쓴 사진을 원본 좌표에 맞추고 안경테만 떼어 둔다 (12번 단계가 얹음)
        a.extra.pop("glasses", None)
        a.extra.pop("glasses_note", None)
        if session.customer.glasses and session.glasses_photo:
            try:
                g = self.prepare(session.glasses_photo, token)
                cut = prepare_glasses(a, g)
                if cut is None:
                    a.extra["glasses_note"] = "안경: 안경 쓴 사진에서 안경테를 찾지 못함"
                else:
                    a.extra["glasses"] = cut
            except Exception as e:   # 안경 사진이 이상해도 보정은 계속한다
                a.extra["glasses_note"] = f"안경: 안경 쓴 사진을 쓰지 못함 ({e})"
        self.pipeline.reset(a)

    # ---------- 보정 방식 (학습설계 3-6)
    def learned_ready(self) -> bool:
        """학습 모델 파일 둘과 onnxruntime이 다 있는지."""
        cfg = self.hub.roles.get("correction_map")
        if not cfg:
            return False
        p = self.hub.file_path("correction_map")
        return (p.exists() and (p.parent / cfg.get("inpaint_file", "inpaint.onnx")).exists()
                and importlib.util.find_spec("onnxruntime") is not None)

    def map_mode(self, session: Session) -> str:
        if session.map_mode != "learned":
            return "rule"
        return "learned" if self.learned_ready() else "fallback"

    # ---------- render
    def chosen_specs(self, session: Session) -> list[Spec]:
        out = []
        for sid in session.customer.purposes:
            try:
                out.append(self.specs.get(sid))
            except KeyError:
                continue
        return out

    def params(self, session: Session) -> RenderParams:
        specs = self.chosen_specs(session)
        c = session.customer
        mode = self.map_mode(session)
        return RenderParams(
            values={
                "name": c.name.strip(),
                "gender": c.gender.value,
                "glasses": c.glasses,
                "crease_ref": session.crease_ref,
                "glasses_strokes": [(st.mode, round(st.radius, 5), [(round(x, 5), round(y, 5)) for x, y in st.pts])
                                    for st in session.glasses_strokes] if c.glasses else [],
                "strength": dict(c.strength.values),
                # 단계는 자기 부위 키만 param_keys에 넣는다 → 다른 부위를 바꾸면 다시 계산하지 않음
                **{f"strength.{k}": round(c.strength.get(k), 2) for k in PARTS},
                "specs": specs,
                "placements": {s.id: session.placement(s.id) for s in specs},
                "bg_color": background_rgb_for(specs) if specs else (255, 255, 255),
                "font": str(self.font) if self.font else None,
                "map_mode": mode,
                "learned_version": session.learned_version if mode == "learned" else "",
            },
            # 학습 모델이면 규칙 단계 중 학습 보정이 대신하는 것을 끄고, 아니면 학습 보정 단계를 끈다
            disabled=frozenset(session.disabled_steps) | (set(REPLACES) if mode == "learned" else
                                                           set() if mode == "fallback" else {"learned_map"}),
        )

    def render(self, session: Session, preview: bool, token: CancelToken | None = None,
               generation: int | None = None, progress=None) -> RenderResult:
        return self.pipeline.render(self.params(session), preview, token, generation, progress)

    def original_preview(self):
        """결과 화면 비교용 원본 (미리보기 해상도)."""
        return self.pipeline._base_frame(True).image
