"""학습 모델 어댑터 (학습설계 3-6): correction_map.onnx(보정 지도) + inpaint.onnx(부분 생성형).

둘 다 사진이야기 수정본으로 처음부터 학습한 모델 (남의 가중치 없음). 만드는 법: training/export_onnx.py.
onnxruntime이 없거나 파일이 없으면 load()에서 오류 → 앱은 규칙 방식으로 돌아간다 (steps/learned.py).
"""
from __future__ import annotations

import threading

import numpy as np

from ..roles import CorrectionMap


class LearnedCorrectionMap(CorrectionMap):
    def __init__(self, config: dict):
        super().__init__(config)
        self._map = self._inp = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._map is not None:
                return
            import onnxruntime as ort
            path = self.config["path"]
            inp = path.parent / self.config.get("inpaint_file", "inpaint.onnx")
            if not inp.exists():
                raise FileNotFoundError(f"모델 파일이 없습니다: {inp.name}")
            so = ort.SessionOptions()
            so.log_severity_level = 3
            # GPU: onnxruntime-directml이 깔려 있으면 DirectML (그래픽카드 종류 상관없음), 아니면 CPU
            prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            if "DmlExecutionProvider" in prov:
                so.enable_mem_pattern = False                       # DirectML이 요구함
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self._map = ort.InferenceSession(str(path), so, providers=prov)
            self._inp = ort.InferenceSession(str(inp), so, providers=prov)

    def predict(self, rgb: np.ndarray, aux: np.ndarray) -> dict[str, np.ndarray]:
        """rgb (H,W,3) float32 0~1, aux (12,H,W) → flow (2,H,W) px · alpha (1,H,W) · gain (3,H,W) log · fill (1,H,W) 로짓."""
        self.load()
        out = self._map.run(None, {"rgb": rgb.transpose(2, 0, 1)[None].astype(np.float32),
                                   "aux": aux[None].astype(np.float32)})
        return {n: o[0] for n, o in zip(("flow", "alpha", "gain", "fill"), out)}

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """img (N,3,256,256) 0~1, mask (N,1,256,256) → (N,3,256,256) 0~1 (구멍 밖도 모델 출력, 섞기는 부르는 쪽)."""
        self.load()
        return self._inp.run(None, {"img": img.astype(np.float32), "mask": mask.astype(np.float32)})[0]

    def close(self) -> None:
        self._map = self._inp = None
