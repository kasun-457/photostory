"""머리 변환 정답·특징 만들기 (head_transform 참고).

사용:  py -3.12 -m training.head_labels --workers 8
결과:  C:\\photostory_data\\head_labels.npz  key, split, s(a,b,tx,ty), c(cx,cy), chin, face_h, feat
       검증 쌍은 정답 변환을 빼고 남는 유동화 크기도 부위별로 적어 둠 (머리 무게 방식 비교).
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .crop_pairs import load_npz
from .dataset import list_items
from .head_transform import face_frame, face_mask, features, fit_similarity, head_weight, similarity_field
from .safety import DEFAULT_WORK

WORK = DEFAULT_WORK
ZONES = ("face", "hair", "body")


def zone_masks(face: np.ndarray, chin: float, region: np.ndarray) -> dict:
    h, w = face.shape
    up = np.zeros((h, w), np.float32)
    up[:int(chin)] = 1
    r = region.astype(np.float32)
    return {"face": face * r, "hair": up * (1 - face) * r, "body": (1 - up) * r}


def residual(flow, pred, zm) -> list[float]:
    e = np.abs(flow - pred).sum(2)
    return [float((e * zm[z]).sum() / max(zm[z].sum(), 1)) for z in ZONES]


def job(args):
    key, split = args
    try:
        with np.load(Path(WORK) / "targets" / f"{key}.npz") as t:
            flow = t["flow"].astype(np.float32) / 2
            region = t["region"] > 127
        meta = load_npz(Path(WORK) / "crops" / f"{key}.npz")
        h, w = flow.shape[:2]
        fm = face_mask(meta, h, w)
        if fm is None or fm.sum() < 100:
            return None
        cx, cy, chin, fh = face_frame(meta)
        s = fit_similarity(flow, fm, (cx, cy))
        out = dict(key=key, split=split, s=s, c=np.array([cx, cy]), chin=chin, face_h=fh, feat=features(meta))
        if split == "val":
            zm = zone_masks(fm.astype(np.float32), chin, region)
            sim = similarity_field(s, (cx, cy), h, w)
            out["res"] = np.array([residual(flow, 0 * flow, zm),
                                   residual(flow, sim * fm[..., None], zm)]
                                  + [residual(flow, sim * head_weight(h, w, chin, fh, fd)[..., None], zm)
                                     for fd in (0.0, 0.35, 0.7, 1.5)])
        return out
    except Exception as e:                 # noqa: BLE001
        print(key, type(e).__name__, e, flush=True)
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    items = [(k, "train") for k in list_items(a.work, "train")] + [(k, "val") for k in list_items(a.work, "val")]
    with Pool(a.workers, initializer=_init, initargs=(str(a.work),)) as pool:
        rows = [r for r in pool.imap(job, items, chunksize=16) if r is not None]
    res = np.stack([r["res"] for r in rows if "res" in r])
    np.savez(Path(a.work) / "head_labels.npz",
             key=np.array([r["key"] for r in rows]), split=np.array([r["split"] for r in rows]),
             s=np.stack([r["s"] for r in rows]), c=np.stack([r["c"] for r in rows]),
             chin=np.array([r["chin"] for r in rows]), face_h=np.array([r["face_h"] for r in rows]),
             feat=np.stack([r["feat"] for r in rows]), res=res)
    print(f"{len(rows)}/{len(items)}쌍. 검증 {len(res)}쌍, 남는 유동화 px (얼굴 / 머리 / 몸):")
    names = ["0 예측", "얼굴 안만", "턱 위 전체(fade 0)", "fade 0.35", "fade 0.7", "fade 1.5"]
    for n, v in zip(names, res.mean(0)):
        print(f"  {n:18s} " + " / ".join(f"{x:.3f}" for x in v))
    s = np.stack([r["s"] for r in rows])
    print("a(크기) 평균·표준편차", s[:, 0].mean().round(5), s[:, 0].std().round(5), "| b(회전)", s[:, 1].mean().round(5), s[:, 1].std().round(5),
          "| tx", s[:, 2].mean().round(3), s[:, 2].std().round(3), "| ty", s[:, 3].mean().round(3), s[:, 3].std().round(3))
    return 0


def _init(work):
    global WORK
    WORK = work


if __name__ == "__main__":
    sys.exit(main())
