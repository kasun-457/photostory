"""학습 보정 (학습설계 3-6): 보정 지도 + 부분 생성형이 피부·명암·대칭·마무리·목 규칙 단계를 대신한다.

- 설정의 '보정 방식'이 학습 모델일 때만 켜진다. 그때 REPLACES의 규칙 단계는 꺼진다 (core/processor.py).
  규칙 방식은 그대로 남아 있어 언제든 돌아갈 수 있다.
- 강도는 지도에 곱한다 (부위별: core/learned_map.part_strengths).
- 모델은 사진마다(해상도마다) 한 번만 돌리고, 강도를 바꾸면 적용만 다시 한다.
- 아직 안 한 것: 대칭 계열을 다시 재서 완전 대칭을 넘지 않게 자르기 (학습설계 3절). 3-7 평가에서 볼 것.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from ..core import learned_map as LM
from ..core.measure import regions as R
from ..core.pipeline import Frame, Step

log = logging.getLogger(__name__)

# 학습 보정이 대신하는 규칙 단계 (학습설계 3-6: 피부·명암·대칭·목·마무리. 콧볼 옆 그림자는 메움이 함)
REPLACES = ("skin", "tone", "nose_shadow", "symmetry", "finish", "neck")
PART_KEYS = ("skin", "tone", "eyes", "brows", "nose", "mouth", "jaw", "neck", "hair")


class LearnedMapStep(Step):
    id = "learned_map"
    title = "학습 보정 (보정 지도·부분 채우기)"
    param_keys = tuple(f"strength.{k}" for k in PART_KEYS) + ("map_mode",)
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
            key = (frame.image.shape, box.key())
            with self._lock:
                if key not in cache:
                    inp = LM.build_input(frame.image, frame.points, frame.regions, seg.segment)
                    maps = cm.predict(inp.rgb, inp.aux)
                    inp.aux = None                       # 다 쓴 입력은 놓아준다
                    cache[key] = (inp, maps)
                inp, maps = cache[key]
        except Exception as e:          # 모델 문제로 보정 전체가 멈추지 않게
            log.exception("학습 보정 실패")
            frame.notes.append(f"학습 보정: 모델을 쓰지 못해 건너뜀 ({type(e).__name__}: {e})")
            return frame

        st = {k: float(params.get(f"strength.{k}", 1.0)) for k in PART_KEYS}
        stg = LM.part_strengths(inp, st)
        masks = [frame.person_mask, frame.hair_mask, frame.skin_mask] + list(frame.masks.values())
        res = LM.apply_maps(frame.image, inp.box, maps, stg, R.face_k(frame.points), masks)
        frame.image = res.image
        frame.person_mask, frame.hair_mask, frame.skin_mask = res.masks[:3]
        frame.masks = dict(zip(frame.masks.keys(), res.masks[3:]))
        names = list(frame.points)
        if names:
            q = LM.forward_points(np.array([frame.points[k] for k in names]), inp.box, maps, stg)
            frame.points = {k: (float(x), float(y)) for k, (x, y) in zip(names, q)}
        frame.regions = {k: LM.forward_points(v, inp.box, maps, stg) if len(v) else v
                         for k, v in frame.regions.items()}

        n_fill = 0
        hole = LM.fill_mask(inp, maps, stg)
        if hole.any():
            # 채운 조각은 색에 영향을 주는 강도(피부·명암·머리카락)가 같으면 다시 쓴다 → 눈·턱 같은 모양 강도만 바꿀 때 빠름
            pk = (key, hash(np.packbits(hole).tobytes()), round(st["skin"], 2), round(st["tone"], 2), round(st["hair"], 2))
            pc = cache.setdefault(("patches",) + pk, {}) if len(cache) < 64 else {}
            try:
                frame.image, n_fill = LM.fill_holes(frame.image, inp.box, hole, cm.inpaint, cache=pc)
            except Exception as e:
                log.exception("부분 채우기 실패")
                frame.notes.append(f"학습 보정: 부분 채우기를 건너뜀 ({type(e).__name__})")
        frame.outputs["learned_map"] = {"mean_flow_px": round(res.mean_flow_px, 2), "fills": n_fill}
        frame.notes.append(f"학습 보정: 유동화 평균 {res.mean_flow_px:.1f}px, 부분 채우기 {n_fill}곳")
        return frame
