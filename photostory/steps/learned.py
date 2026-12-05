"""학습 보정 (학습설계 3-6): 보정 지도 + 부분 생성형이 피부·명암·대칭·마무리·목 규칙 단계를 대신한다.

- 설정의 '보정 방식'이 학습 모델일 때만 켜진다. 그때 REPLACES의 규칙 단계는 꺼진다 (core/processor.py).
  규칙 방식은 그대로 남아 있어 언제든 돌아갈 수 있다.
- 강도는 지도에 곱한다 (부위별: core/learned_map.part_strengths).
- 모델은 사진마다(해상도마다) 한 번만 돌리고, 강도를 바꾸면 적용만 다시 한다.
- 부분 채우기는 지금 꺼 둠 (FILL, 3-7 평가에서 수정본과 더 멀어짐).
- 대칭 계열(얼굴형·코·입·눈)은 적용 뒤 다시 재서, 완전 대칭을 넘어간 부위는 그 부위 유동화 강도를
  0을 지나는 지점까지 줄여 한 번 더 적용한다 (설계서 2-3, 학습설계 3절). 전·후 값은 규칙 대칭 단계처럼
  outputs["symmetry"]에 남긴다 (설계서 3-3 비대칭 검사).
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from ..core import learned_map as LM
from ..core.measure import regions as R
from ..core.measure.template import measure_template
from ..core.pipeline import Frame, Step

log = logging.getLogger(__name__)

# 학습 보정이 대신하는 규칙 단계 (학습설계 3-6: 명암·대칭·목·마무리. 콧볼 옆 그림자는 메움이 함)
# 피부(규칙 스냅숏 1 섞기, 확실한 점은 남김)는 학습 보정 뒤에도 그대로 한다 (3-7): 학습의 피부 비율이 약하고 얼룩덜룩해
# 피부가 얼룩지고 흉터가 남는다는 성현님 확인. 함께 하면 수정본과의 차이도 조금 줄었다 (검증 15장, 얼굴 5.39 → 5.36).
# 규칙 명암(닷징·버닝)을 함께 하면 오히려 멀어져서(5.51) 넣지 않는다.
REPLACES = ("tone", "nose_shadow", "symmetry", "finish", "neck")
PART_KEYS = ("skin", "tone", "eyes", "brows", "nose", "mouth", "jaw", "neck", "hair")
# 비대칭 값(symmetry._asym) → 그 값을 움직이는 유동화 부위
SYM_PART = {"볼라인": "jaw", "턱선": "jaw", "코": "nose", "입": "mouth", "눈동자": "eyes"}
# 부분 채우기(부분 생성형)는 기본으로 끈다 (3-7 평가, 검증 60장): 메운 자리가 피부·머리카락·옷·경계 어디서나
# 수정본과 더 멀어졌다 (예: 피부 21.6 → 24.6). 넥타이 문양·단추·목걸이·귀·턱선 가장자리까지 지웠다.
# 확률 문턱을 올리면 남는 덩어리가 없다. 메움 모델을 다시 학습할 때까지 꺼 둔다.
FILL = False
SYM_MIN = 2.0        # 원본 px: 원래 이만큼은 어긋나 있어야 넘침을 따진다
SYM_TOL = 1.0        # 원본 px: 반대쪽으로 이만큼 넘어가야 자른다


PART_NAMES = {"jaw": "얼굴형", "nose": "코", "mouth": "입", "eyes": "눈"}


def _sym(t, p, gender, cx) -> dict[str, float]:
    """비대칭 값 (symmetry._asym). 볼라인·턱선은 사진에서 다시 찾은 선(basis '영상')일 때만 — 추정한 선은 믿지 않는다."""
    from .symmetry import _asym
    out = _asym(t, p, gender, cx)
    for lid, name in ((("초록", "E")[gender != "여"], "볼라인"), (("자주", "D")[gender != "여"], "턱선")):
        line = t.get(lid)
        if line is None or line.basis != "영상":
            out.pop(name, None)
    return out


class LearnedMapStep(Step):
    id = "learned_map"
    title = "학습 보정 (보정 지도·부분 채우기)"
    param_keys = tuple(f"strength.{k}" for k in PART_KEYS) + ("map_mode", "gender", "learned_version")
    cache = True

    def __init__(self) -> None:
        self.hub = None
        self._lock = threading.Lock()

    def attach(self, hub) -> None:
        self.hub = hub

    def _models(self):
        from ..models.roles import CorrectionMap, PersonSegmentation
        return (self.hub.get("correction_map", CorrectionMap),
                self.hub.get("person_segmentation", PersonSegmentation))

    def run(self, frame: Frame, analysis, params) -> Frame:
        mode = params.get("map_mode", "rule")
        if mode == "fallback":
            frame.notes.append("학습 보정: 학습 모델 파일(또는 onnxruntime)이 없어 규칙 방식으로 보정함")
            return frame
        if mode != "learned" or self.hub is None:
            return frame
        if not all(k in frame.points for k in ("왼눈_바깥꼭짓점", "오른눈_바깥꼭짓점", "이마_위")):
            frame.notes.append("학습 보정: 얼굴 점이 부족해 건너뜀")
            return frame
        try:
            cm, seg = self._models()
            box = LM.crop_box(frame.points)
            cache = analysis.extra.setdefault("learned_cache", {}) if analysis is not None else {}
            version = str(params.get("learned_version", "") or "")
            mpath = self.hub.learned_path(version)
            if version and mpath == self.hub.file_path("correction_map"):
                frame.notes.append(f"학습 보정: 고른 버전 {version}의 모델 파일이 없어 기본 모델로 보정함")
            key = (frame.image.shape, box.key(), str(mpath))
            with self._lock:
                if key not in cache:
                    inp = LM.build_input(frame.image, frame.points, frame.regions, seg.segment)
                    maps = cm.predict(inp.rgb, inp.aux, mpath)
                    inp.aux = None                       # 다 쓴 입력은 놓아준다
                    prot = LM.glasses_protect(frame.masks.get("장식"), inp)
                    if prot is not None:                 # 안경을 쓴 사진: 테는 움직이지도 흐리지도 않게
                        inp.masks["protect"] = prot
                    cache[key] = (inp, maps)
                inp, maps = cache[key]
        except Exception as e:          # 모델 문제로 보정 전체가 멈추지 않게
            log.exception("학습 보정 실패")
            frame.notes.append(f"학습 보정: 모델을 쓰지 못해 건너뜀 ({type(e).__name__}: {e})")
            return frame

        st = {k: float(params.get(f"strength.{k}", 1.0)) for k in PART_KEYS}
        gender = params.get("gender", "여")
        sym = "얼굴윤곽" in frame.regions
        if sym:
            try:
                k = R.face_k(frame.points)
                t0 = measure_template(frame, gender)
                cx = t0.center_x
                before = _sym(t0, frame.points, gender, cx)
            except Exception:           # 얼굴 점이 모자라 잴 수 없으면 자르기 없이
                log.warning("학습 보정: 대칭을 재지 못해 넘침 자르기를 건너뜀", exc_info=True)
                sym = False
        out, res = self._apply(frame, inp, maps, st)
        clamped = []
        if sym:
            after = _sym(measure_template(out, gender), out.points, gender, cx)
            # 유동화가 움직일 수 있는 것보다 크게 바뀐 값은 다른 경계를 잡은 것 (잘못 잼) → 따지지 않음
            reach = 2 * float(np.abs(maps["flow"]).max()) * 2.0 / inp.box.s * max(st.values()) + SYM_TOL * k
            cut = {}
            for name, b in before.items():
                a, part = after.get(name), SYM_PART.get(name)
                if a is None or part is None or st[part] <= 0 or abs(a - b) > reach:
                    continue
                if abs(b) >= SYM_MIN * k and a * b < 0 and abs(a) > SYM_TOL * k:
                    cut[part] = min(cut.get(part, 1.0), b / (b - a))     # 0을 지나는 비율 (강도에 거의 비례)
            if cut:
                st2 = dict(st)
                for part, f in cut.items():
                    st2[part] = st[part] * max(0.0, f)
                    clamped.append(f"{PART_NAMES[part]} {round(100 * st[part])}→{round(100 * st2[part])}%")
                out, res = self._apply(frame, inp, maps, st2)
                st = st2
                after = _sym(measure_template(out, gender), out.points, gender, cx)
            out.outputs["symmetry"] = {"moved": ["학습 보정"] + [f"넘침 자름: {c}" for c in clamped],
                                       "before": before, "after": after}
        frame = out
        stg = LM.part_strengths(inp, st)

        n_fill = 0
        hole = LM.fill_mask(inp, maps, stg) if FILL else None
        if hole is not None and hole.any():
            # 채운 조각은 색에 영향을 주는 강도(피부·명암·머리카락)가 같으면 다시 쓴다 → 눈·턱 같은 모양 강도만 바꿀 때 빠름
            pk = (key, hash(np.packbits(hole).tobytes()), round(st["skin"], 2), round(st["tone"], 2), round(st["hair"], 2))
            pc = cache.setdefault(("patches",) + pk, {}) if len(cache) < 64 else {}
            try:
                frame.image, n_fill = LM.fill_holes(frame.image, inp.box, hole, cm.inpaint, cache=pc,
                                                     skin=frame.skin_mask)
            except Exception as e:
                log.exception("부분 채우기 실패")
                frame.notes.append(f"학습 보정: 부분 채우기를 건너뜀 ({type(e).__name__})")
        frame.outputs["learned_map"] = {"mean_flow_px": round(res.mean_flow_px, 2), "fills": n_fill}
        if "protect" in inp.masks:
            frame.notes.append("학습 보정: 안경테는 움직이지 않게 둠")
        frame.notes.append(f"학습 보정: 유동화 평균 {res.mean_flow_px:.1f}px, 부분 채우기 {n_fill}곳"
                           + (f", 완전 대칭을 넘지 않게 {', '.join(clamped)}" if clamped else ""))
        return frame

    @staticmethod
    def _apply(frame: Frame, inp, maps, st: dict) -> tuple[Frame, "LM.Applied"]:
        """지도를 강도 st로 적용한 새 Frame (이미지·마스크·점·부위를 같은 유동화로 옮김)."""
        stg = LM.part_strengths(inp, st)
        f = frame.copy()
        masks = [f.person_mask, f.hair_mask, f.skin_mask] + list(f.masks.values())
        res = LM.apply_maps(f.image, inp.box, maps, stg, R.face_k(f.points), masks)
        f.image = res.image
        f.person_mask, f.hair_mask, f.skin_mask = res.masks[:3]
        f.masks = dict(zip(f.masks.keys(), res.masks[3:]))
        names = list(f.points)
        if names:
            q = LM.forward_points(np.array([f.points[k] for k in names]), inp.box, maps, stg)
            f.points = {k: (float(x), float(y)) for k, (x, y) in zip(names, q)}
        f.regions = {k: LM.forward_points(v, inp.box, maps, stg) if len(v) else v for k, v in f.regions.items()}
        return f, res
