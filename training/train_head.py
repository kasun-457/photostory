"""머리 변환 (a, b, tx, ty) 예측기 학습 — 얼굴 점·마스크 윤곽 특징에서 (head_labels.npz 필요).

사용:  py -3.12 -m training.train_head --name head3
비교:  0 예측 / 학습 평균 / 릿지 / 작은 MLP. 검증 지표 = 예측 변환을 뺀 뒤 남는 유동화 (얼굴·머리·몸, px).
결과:  C:\\photostory_data\\runs\\{name}\\head.pt  (가장 좋은 것, 특징 정규화 포함), log.txt
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from . import head_labels as hl
from .crop_pairs import load_npz
from .head_transform import FADE, face_mask, head_weight, similarity_field
from .safety import DEFAULT_SOURCE, DEFAULT_WORK, check_output

SCALE_S = np.array([100.0, 100.0, 1.0, 1.0])     # a·b는 1% 단위, tx·ty는 px 단위로 맞춰 손실 균형


class HeadMLP(torch.nn.Module):
    def __init__(self, n_in: int, hidden: int = 256, drop: float = 0.2):
        super().__init__()
        self.mu = torch.nn.Parameter(torch.zeros(n_in), requires_grad=False)
        self.sd = torch.nn.Parameter(torch.ones(n_in), requires_grad=False)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, hidden), torch.nn.GELU(), torch.nn.Dropout(drop),
            torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Dropout(drop),
            torch.nn.Linear(hidden, 4))
        self.register_buffer("scale", torch.tensor(SCALE_S, dtype=torch.float32))

    def forward(self, f):
        """특징 → (a, b, tx, ty) 실제 단위."""
        return self.net((f - self.mu) / self.sd) / self.scale


def eval_job(args):
    key, s, c, chin, fh = args
    with np.load(Path(hl.WORK) / "targets" / f"{key}.npz") as t:
        flow = t["flow"].astype(np.float32) / 2
        region = t["region"] > 127
    h, w = flow.shape[:2]
    fm = face_mask(load_npz(Path(hl.WORK) / "crops" / f"{key}.npz"), h, w).astype(np.float32)
    zm = hl.zone_masks(fm, chin, region)
    out = []
    for si in s:
        pred = similarity_field(si, c, h, w, head_weight(h, w, chin, fh, FADE))
        out.append(hl.residual(flow, pred, zm))
    return np.array(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--name", default="head3")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run = check_output(a.work / "runs" / a.name, (DEFAULT_SOURCE,))
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    d = np.load(a.work / "head_labels.npz")
    tr, va = d["split"] == "train", d["split"] == "val"
    X, S = d["feat"].astype(np.float64), d["s"].astype(np.float64)
    X = np.nan_to_num(X)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    preds = {"0 예측": np.zeros_like(S[va]), "학습 평균": np.broadcast_to(S[tr].mean(0), S[va].shape)}

    # 릿지 (단위 맞춘 목표)
    T = S * SCALE_S
    Zb = np.hstack([Z, np.ones((len(Z), 1))])
    best_r = None
    for lam in (1, 10, 100, 1000):
        W = np.linalg.solve(Zb[tr].T @ Zb[tr] + lam * np.eye(Zb.shape[1]), Zb[tr].T @ T[tr])
        e = np.abs(Zb[va] @ W - T[va]).mean()
        if best_r is None or e < best_r[0]:
            best_r = (e, lam, W)
    preds[f"릿지 (λ={best_r[1]})"] = Zb[va] @ best_r[2] / SCALE_S

    # MLP
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = HeadMLP(X.shape[1]).to(dev)
    net.mu.data = torch.tensor(mu, dtype=torch.float32, device=dev)
    net.sd.data = torch.tensor(sd, dtype=torch.float32, device=dev)
    Xt, St = torch.tensor(X, dtype=torch.float32, device=dev), torch.tensor(S, dtype=torch.float32, device=dev)
    sc = net.scale
    opt = torch.optim.AdamW(net.net.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    itr = np.flatnonzero(tr)
    best_m = (float("inf"), None)
    for ep in range(a.epochs):
        net.train()
        for idx in np.array_split(np.random.permutation(itr), max(1, len(itr) // 256)):
            loss = torch.nn.functional.smooth_l1_loss(net(Xt[idx]) * sc, St[idx] * sc)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            e = float((net(Xt[va]) * sc - St[va] * sc).abs().mean())
        if e < best_m[0]:
            best_m = (e, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best_m[1])
    with torch.no_grad():
        preds["MLP"] = net(Xt[va]).cpu().numpy().astype(np.float64)
    preds["정답 (한계)"] = S[va]

    names = list(preds)
    stack = np.stack([preds[n] for n in names], 1)            # (N, M, 4)
    jobs = [(d["key"][i], stack[j], d["c"][i], float(d["chin"][i]), float(d["face_h"][i]))
            for j, i in enumerate(np.flatnonzero(va))]
    with Pool(a.workers, initializer=hl._init, initargs=(str(a.work),)) as pool:
        res = np.stack(pool.map(eval_job, jobs, chunksize=16)).mean(0)    # (M, 3)
    lines = [f"검증 {int(va.sum())}쌍, 머리 변환을 뺀 뒤 남는 유동화 px (얼굴 / 머리 / 몸), fade {FADE}"]
    for n, r, p in zip(names, res, np.moveaxis(stack, 1, 0)):
        pe = np.abs(p - S[va]).mean(0)
        lines.append(f"  {n:14s} {r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f}   변수 오차 a {pe[0] * 100:.3f}% b {np.degrees(pe[1]):.3f}° tx {pe[2]:.2f} ty {pe[3]:.2f}")
    lines.append(f"MLP 가장 좋은 epoch {best_m[2]}")
    txt = "\n".join(lines)
    print(txt)
    (run / "log.txt").write_text(txt, encoding="utf-8")
    torch.save(dict(model=net.state_dict(), n_in=X.shape[1], fade=FADE), run / "head.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
