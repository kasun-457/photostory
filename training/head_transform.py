"""머리 전체 변환 (보정 지도 v3, 학습설계 3-4 보충).

v1·v2 분석 (진행상황 2026-11-30): 얼굴 안 유동화의 절반쯤은 몸에 대해 머리를 통째로 키우거나 줄이고 돌리고 옮긴 것
(닮음 변환 하나로 맞추면 얼굴 안 2.18px → 1.14px). 화소마다 맞히는 보정 지도는 이것을 1/3만 냄.
여기서는 사진 한 장에 숫자 4개 (a, b, tx, ty) 로 머리 변환을 따로 다룬다.

좌표: 보정 지도와 같은 1/2 해상도 (704×864) px. 수정본 화소 x는 원본의 x + flow(x) 에서 왔다.
닮음 유동화 (얼굴 중심 c 기준, d = x − c):
  flow_x = a·dx − b·dy + tx
  flow_y = b·dx + a·dy + ty
  a ≈ 크기 변화(비율), b ≈ 회전(라디안)
머리 무게 w(x): 턱 위 1, 턱에서 아래로 fade·얼굴 높이에 걸쳐 0으로 (목에서 몸으로 이어지게).
"""
from __future__ import annotations

import cv2
import numpy as np

SCALE = 0.5                     # 조각(1408×1728) → 지도(704×864)
FADE = 0.35                     # 턱 아래로 얼굴 높이의 이만큼에 걸쳐 머리 무게를 0으로


def face_mask(meta: dict, h: int, w: int) -> np.ndarray | None:
    p = meta.get("regions", {}).get("얼굴윤곽")
    if p is None:
        return None
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(p, np.float64) * SCALE).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m


def face_frame(meta: dict) -> tuple[float, float, float, float]:
    """얼굴 중심 (cx, cy), 턱 y, 얼굴 높이 — 지도 좌표."""
    p = np.asarray(meta["regions"]["얼굴윤곽"], np.float64) * SCALE
    return float(p[:, 0].mean()), float(p[:, 1].mean()), float(p[:, 1].max()), float(np.ptp(p[:, 1]))


def fit_similarity(flow: np.ndarray, mask: np.ndarray, c: tuple[float, float]) -> np.ndarray:
    """mask 안 flow에 가장 잘 맞는 닮음 (a, b, tx, ty)."""
    yy, xx = np.nonzero(mask)
    dx, dy = xx - c[0], yy - c[1]
    A = np.zeros((2 * len(xx), 4))
    A[0::2] = np.stack([dx, -dy, np.ones_like(dx), np.zeros_like(dx)], 1)
    A[1::2] = np.stack([dy, dx, np.zeros_like(dx), np.ones_like(dx)], 1)
    s, *_ = np.linalg.lstsq(A, flow[yy, xx].astype(np.float64).reshape(-1), rcond=None)
    return s


def head_weight(h: int, w: int, chin: float, face_h: float, fade: float = FADE) -> np.ndarray:
    y = np.arange(h, dtype=np.float32)[:, None]
    col = np.clip(1 - (y - chin) / max(fade * face_h, 1), 0, 1)
    return np.broadcast_to(col, (h, w)).astype(np.float32)


def similarity_field(s, c, h: int, w: int, weight: np.ndarray | None = None) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xs - c[0], ys - c[1]
    f = np.stack([s[0] * dx - s[1] * dy + s[2], s[1] * dx + s[0] * dy + s[3]], -1)
    return f * weight[..., None] if weight is not None else f


# 특징: 조각 좌표의 얼굴 점 (얼굴 중심 기준, 얼굴 폭으로 나눔) + 사람·머리카락 마스크 윤곽 몇 줄
FEAT_ROWS = (-0.9, -0.5, 0.0, 0.3, 0.6, 1.0, 1.5)     # 얼굴 중심에서 얼굴 높이 배수만큼 아래(−는 위) 줄


def _extent(m: np.ndarray, y: int) -> tuple[float, float]:
    if not 0 <= y < m.shape[0]:
        return 0.0, 0.0
    xs = np.flatnonzero(m[y] > 128)
    return (float(xs[0]), float(xs[-1])) if xs.size else (0.0, 0.0)


def features(meta: dict) -> np.ndarray:
    pts = meta["points"]
    p = np.asarray(meta["regions"]["얼굴윤곽"], np.float64)
    c = p.mean(0)
    fw, fh = float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1]))
    f = [fw / 384, fh / 384]
    for k in sorted(pts):
        q = (np.asarray(pts[k], np.float64) - c) / fw
        f += [q[0], q[1]]
    le, re = np.asarray(pts["왼눈_홍채중심"], np.float64), np.asarray(pts["오른눈_홍채중심"], np.float64)
    f.append(np.arctan2(re[1] - le[1], re[0] - le[0]) if re[0] > le[0] else np.arctan2(le[1] - re[1], le[0] - re[0]))
    for name in ("person", "hair"):
        m = meta["masks"][name]
        sy = m.shape[0] / 1728
        for r in FEAT_ROWS:
            x0, x1 = _extent(m, int((c[1] + r * fh) * sy))
            f += [(x0 / sy - c[0]) / fw, (x1 / sy - c[0]) / fw]
        ys = np.flatnonzero((m > 128).any(1))
        f.append(((ys[0] / sy - c[1]) / fh) if ys.size else 0.0)
    return np.asarray(f, np.float32)


# 보정 지도 v3: 머리 통째 회전·이동은 사진마다 제각각이라 얼굴 점으로 맞힐 수 없음 (train_head: MLP ≈ 0 예측).
# 그래서 학습 때는 배치(affine)처럼 '주어진 것'으로 넘겨 정답 유동화에서 빼고, 모델은 나머지(얼굴 다듬기 등)만 배운다.
# 앱에서는 0 (맞히지 않음). 크기(a)는 머리카락과 따로 놀아(머리 오차가 커짐) 빼지 않고 모델 몫으로 둔다.
def load_rigid(work) -> dict:
    """head_labels.npz → {key: (회전·이동만 남긴 s, c, chin, face_h)}."""
    from pathlib import Path
    d = np.load(Path(work) / "head_labels.npz")
    out = {}
    for k, s, c, chin, fh in zip(d["key"], d["s"], d["c"], d["chin"], d["face_h"]):
        out[str(k)] = (np.array([0.0, s[1], s[2], s[3]]), (float(c[0]), float(c[1])), float(chin), float(fh))
    return out


def rigid_field(entry, h: int, w: int) -> np.ndarray:
    s, c, chin, fh = entry
    return similarity_field(s, c, h, w, head_weight(h, w, chin, fh)).astype(np.float32)
