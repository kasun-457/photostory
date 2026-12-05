"""3-4 보정 지도 모델 학습 (학습설계 2·3).

사용:
  py -3.12 -m training.train_map --name smoke --steps 300             # 짧게 돌려 보기
  py -3.12 -m training.train_map --name v1 --steps 40000              # 본 학습 (이어서: --resume)
  py -3.12 -m training.train_map --name v2 --steps 30000 --batch 5 --flow-w 0.5 --ms-recon 3 --bg-flow-w 0.05
      --init C:/photostory_data/runs/v1/best.pt              # v2: 유동화를 더 배우게 (v1에서 이어 받음)

손실 (사람 영역 안에서만, 배경은 규칙 단계가 맡음):
  지도   : 유동화 L1 · 피부 비율 L1 · 톤 배율 L1(1/4 해상도) · 메움 BCE
  결과   : 예측 지도를 원본에 적용(apply_maps, 배치는 정답 것)한 것 vs 수정본 L1. 메움 자리는 뺌
           → 정답 지도를 정확히 못 뽑은 곳도 결과로 배운다
결과: C:\\photostory_data\\runs\\{name}\\  last.pt, best.pt, log.csv, previews/
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import MapDataset, list_items
from .model import apply_maps, build
from .safety import DEFAULT_SOURCE, DEFAULT_WORK, check_output

LAMBDA = dict(flow=0.1, alpha=1.0, gain=4.0, fill=0.2, recon=5.0)


def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (x * m).sum() / m.sum().clamp_min(1.0)


def full_flow(flow: torch.Tensor, b: dict) -> torch.Tensor:
    """v3: 주어진 머리 통째 회전·이동(b['head'])을 더한 유동화. 없으면 그대로."""
    return flow + b["head"] if "head" in b else flow


def losses(pred: dict, b: dict, lam: dict | None = None, ms: int = 1, bg: float = 0.0,
           face_w: float = 0.0) -> dict[str, torch.Tensor]:
    """ms: 결과 손실을 1, 1/2, 1/4 … 해상도 몇 단계에서 볼지 (v2: 3). 줄인 해상도에서도 비교하면
    유동화가 크게 틀렸을 때도 기울기가 닿는다 (grid_sample 기울기는 이웃 화소만 봄).
    bg: 사람 영역 밖 유동화를 0으로 당기는 무게 (v1 미리보기의 배경 띠).
    face_w (v4): 결과 손실에서 얼굴 안(aux 0 = 얼굴윤곽)을 1+face_w배로. 성현님이 보는 곳은 얼굴 (하이라이트·윤곽)."""
    lam = lam or LAMBDA
    m = b["region"]
    out = {}
    out["flow"] = masked_mean((pred["flow"] - b["flow"]).abs().sum(1, keepdim=True), m)
    out["alpha"] = masked_mean((pred["alpha"] - b["alpha"]).abs(), m)
    g = F.avg_pool2d(pred["gain"], 2)
    out["gain"] = masked_mean((g - b["gain"]).abs().mean(1, keepdim=True), F.avg_pool2d(m, 2))
    pw = torch.tensor(5.0, device=m.device)
    ft = b["fill_psd"] if "fill_psd" in b else b["fill"]
    bce = F.binary_cross_entropy_with_logits(pred["fill"], ft, pos_weight=pw, reduction="none")
    out["fill"] = masked_mean(bce, m)
    rec = apply_maps(b["rgb"], b["s1"], full_flow(pred["flow"], b), b["affine"], pred["gain"], pred["alpha"])
    rm = m * (1 - b["fill"])
    if face_w:
        rm = rm * (1 + face_w * b["aux"][:, :1])
    rl = []
    for i in range(ms):
        k = 2 ** i
        x, y, w = (rec, b["ret"], rm) if k == 1 else (F.avg_pool2d(rec, k), F.avg_pool2d(b["ret"], k), F.avg_pool2d(rm, k))
        rl.append(masked_mean((x - y).abs().mean(1, keepdim=True), w))
    out["recon"] = sum(rl) / len(rl)
    if bg:
        out["bg_flow"] = masked_mean(pred["flow"].abs().sum(1, keepdim=True), 1 - m)
    out["total"] = sum(lam.get(k, bg if k == "bg_flow" else 0) * v for k, v in out.items())
    return out


@torch.no_grad()
def evaluate(net, loader, device, max_batches: int = 0) -> dict[str, float]:
    """평균 손실 + 결과 오차(0~255): 원본 그대로 / 정답 지도 적용 / 예측 지도 적용."""
    net.eval()
    acc: dict[str, float] = {}
    n = 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = net(b["rgb"], b["aux"], b["year"])
        pred = {k: v.float() for k, v in pred.items()}
        ls = losses(pred, b)
        m = b["region"] * (1 - b["fill"])
        err = lambda x: float(masked_mean((x - b["ret"]).abs().mean(1, keepdim=True), m)) * 255  # noqa: E731
        vals = {k: float(v) for k, v in ls.items()}
        vals["err_raw"] = err(b["rgb"])
        vals["err_target"] = err(apply_maps(b["rgb"], b["s1"], full_flow(b["flow"], b), b["affine"], b["gain"], b["alpha"]))
        out_p = apply_maps(b["rgb"], b["s1"], full_flow(pred["flow"], b), b["affine"], pred["gain"], pred["alpha"])
        vals["err_pred"] = err(out_p)
        fm = m * b["aux"][:, :1]
        vals["err_face"] = float(masked_mean((out_p - b["ret"]).abs().mean(1, keepdim=True), fm)) * 255
        for k, v in vals.items():
            acc[k] = acc.get(k, 0.0) + v
        n += 1
    net.train()
    return {k: v / max(n, 1) for k, v in acc.items()}


@torch.no_grad()
def save_previews(net, ds: MapDataset, keys: list[str], device, path: Path) -> None:
    """원본 | 수정본 | 예측 적용 | 정답 피부 | 예측 피부 | 정답 유동화 크기 | 예측 유동화 크기 | 예측 메움."""
    net.eval()
    rows = []
    for k in keys:
        s = ds.load(k)
        b = {n: v[None].to(device) for n, v in s.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            p = net(b["rgb"], b["aux"], b["year"])
        p = {n: v.float() for n, v in p.items()}
        rec = apply_maps(b["rgb"], b["s1"], full_flow(p["flow"], b), b["affine"], p["gain"], p["alpha"])
        img = lambda t: (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)  # noqa: E731
        def cmap(t, vmax):
            g = (t[0, 0].clamp(0, vmax) / vmax * 255).byte().cpu().numpy()
            return cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        mag = lambda f: f.pow(2).sum(1, keepdim=True).sqrt()  # noqa: E731
        rows.append(np.hstack([img(b["rgb"]), img(b["ret"]), img(rec), cmap(b["alpha"], 1), cmap(p["alpha"], 1),
                               cmap(mag(b["flow"]), 8), cmap(mag(p["flow"]), 8), cmap(torch.sigmoid(p["fill"]), 1)]))
    sheet = cv2.resize(np.vstack(rows), None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    net.train()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=50)
    ap.add_argument("--flow-w", type=float, default=LAMBDA["flow"], help="유동화 지도 손실 무게 (v1 0.1)")
    ap.add_argument("--ms-recon", type=int, default=1, help="결과 손실 해상도 단계 수 (v1 1)")
    ap.add_argument("--bg-flow-w", type=float, default=0.0, help="사람 밖 유동화를 0으로 (v1 0)")
    ap.add_argument("--head-given", action="store_true",
                    help="v3: 머리 통째 회전·이동(head_labels.npz)을 배치처럼 주어진 것으로 (정답 유동화에서 뺌)")
    ap.add_argument("--init", type=Path, default=None, help="처음 값으로 쓸 다른 학습의 .pt (이어 하기가 아닐 때)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--subset", type=int, default=0, help="학습 짝을 고르게 N개만 (외우기 시험 등)")
    ap.add_argument("--val-train", action="store_true", help="검증을 학습 짝으로 (외우기 시험: 모델이 얼마나 맞출 수 있나)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", default="", help="v4: 층 너비 (쉼표). 비우면 v1 크기 16,48,96,192,256")
    ap.add_argument("--attn", type=int, default=2, help="가운데 주의 층 수 (v1 2)")
    ap.add_argument("--year", action="store_true", help="v4: 보정한 해를 입력으로")
    ap.add_argument("--face-w", type=float, default=0.0, help="v4: 결과 손실 얼굴 무게 더하기 (v1 0)")
    ap.add_argument("--psd-fill", action="store_true",
                    help="v4 메움: 수정과정.psd 짝만, 메움 정답을 칠한 곳(psd_paint)으로, 마지막 층(head)만 학습")
    ap.add_argument("--ema", type=float, default=0.0, help="v5: 가중치 이동 평균 (예 0.999). 검증·저장은 평균 가중치로")
    ap.add_argument("--lam", default="", help="v5: 손실 무게 덮어쓰기 (예 alpha=0.3,gain=1)")
    ap.add_argument("--recon-w", type=float, default=LAMBDA["recon"], help="v5: 결과 손실 무게 (v1~v4 5)")
    ap.add_argument("--drop-bad", action="store_true", help="v4: 정답 지도로도 설명 안 되는 짝(위 2%%) 학습에서 뺌")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    work = check_output(a.work, (DEFAULT_SOURCE,))
    run = check_output(work / "runs" / a.name, (DEFAULT_SOURCE,))
    run.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_keys, val_keys = list_items(work, "train"), list_items(work, "val")
    if len(val_keys) < 20:          # 정답 지도가 아직 앞쪽(오래된) 짝만 있을 때: 학습 쪽 끝 5%를 잠시 검증으로
        cut = max(20, len(train_keys) // 20)
        train_keys, val_keys = train_keys[:-cut], train_keys[-cut:]
        print(f"검증 짝이 아직 적어서 학습 쪽 {cut}쌍을 검증으로 씀", flush=True)
    if a.drop_bad:
        from .dataset import bad_pairs
        bad = bad_pairs(work)
        n0 = len(train_keys)
        train_keys = [k for k in train_keys if k not in bad]
        print(f"설명 안 되는 짝 {n0 - len(train_keys)}개 뺌", flush=True)
    if a.psd_fill:
        from .dataset import psd_keys
        pk = set(psd_keys(work))
        train_keys, val_keys = [k for k in train_keys if k in pk], [k for k in val_keys if k in pk]
    if a.subset:
        train_keys = train_keys[::max(1, len(train_keys) // a.subset)][:a.subset]
    if a.val_train:
        val_keys = list(train_keys)
    print(f"학습 {len(train_keys)} / 검증 {len(val_keys)}", flush=True)
    head = None
    if a.head_given:
        from .head_transform import load_rigid
        head = load_rigid(work)
        print(f"머리 통째 회전·이동을 주어진 것으로 ({len(head)}쌍)", flush=True)
    tr = MapDataset(work, train_keys, augment=True, head=head, psd_fill=a.psd_fill)
    va = MapDataset(work, val_keys, head=head, psd_fill=a.psd_fill)
    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)
    vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)

    net = build(vars(a), checkpoint=True).to(device)
    print(f"모델 매개변수 {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
    lam = LAMBDA | {"flow": a.flow_w, "recon": a.recon_w}
    for kv in filter(None, a.lam.split(",")):
        k_, v_ = kv.split("=")
        lam[k_.strip()] = float(v_)
    print("손실 무게", lam, flush=True)
    if a.init and not (a.resume and (run / "last.pt").exists()):
        net.load_state_dict(torch.load(a.init, map_location=device)["model"])
        print(f"처음 값: {a.init}", flush=True)
    if a.psd_fill:            # 메움 출력만 배운다: 마지막 층만 풀고, 손실도 메움만 (다른 출력 줄은 기울기 0, 감쇠 0)
        for n_, p_ in net.named_parameters():
            p_.requires_grad = n_.startswith("head.")
        lam = {k: (1.0 if k == "fill" else 0.0) for k in LAMBDA}
        opt = torch.optim.AdamW([p_ for p_ in net.parameters() if p_.requires_grad], a.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    warm = min(1000, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    step, best = 0, float("inf")
    ema = None
    if a.ema:
        ema = copy.deepcopy(net).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device)
        net.load_state_dict(ck.get("raw", ck["model"]))
        if ema is not None:
            ema.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck.get("best", best)
        print(f"이어서: {step}걸음부터", flush=True)

    crit = "fill" if a.psd_fill else "err_pred"     # 가장 좋은 것 고르는 기준
    log_path = run / "log.csv"
    log_new = not log_path.exists()
    logf = open(log_path, "a", newline="", encoding="utf-8")
    logw = None
    preview_keys = val_keys[:4]
    t0, run_acc, run_n = time.perf_counter(), {}, 0
    net.train()
    while step < a.steps:
        for b in tl:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = net(b["rgb"], b["aux"], b["year"])
            pred = {k: v.float() for k, v in pred.items()}
            ls = losses(pred, b, lam, a.ms_recon, a.bg_flow_w, a.face_w)
            opt.zero_grad(set_to_none=True)
            ls["total"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                with torch.no_grad():
                    d = min(a.ema, (1 + step) / (10 + step))
                    for pe, p_ in zip(ema.parameters(), net.parameters()):
                        pe.lerp_(p_, 1 - d)
                    for be, b_ in zip(ema.buffers(), net.buffers()):
                        be.copy_(b_)
            for k, v in ls.items():
                run_acc[k] = run_acc.get(k, 0.0) + float(v)
            run_n += 1
            if step % 50 == 0:
                el = time.perf_counter() - t0
                msg = " ".join(f"{k} {v / run_n:.4f}" for k, v in run_acc.items())
                print(f"[{step}/{a.steps}] {msg}  lr {sched.get_last_lr()[0]:.1e}  {el / 50:.2f}초/걸음", flush=True)
                t0, run_acc, run_n = time.perf_counter(), {}, 0
            if step % a.val_every == 0 or step == a.steps:
                evnet = ema if ema is not None else net
                ev = evaluate(evnet, vl, device, a.val_batches)
                print(f"  검증 {step}: 결과 오차 원본 {ev['err_raw']:.2f} → 정답 지도 {ev['err_target']:.2f}"
                      f" / 예측 지도 {ev['err_pred']:.2f} (얼굴 {ev['err_face']:.2f})  (손실 {ev['total']:.4f})", flush=True)
                row = {"step": step, **ev}
                if logw is None:
                    logw = csv.DictWriter(logf, fieldnames=list(row))
                    if log_new:
                        logw.writeheader()
                logw.writerow(row)
                logf.flush()
                ck = dict(model=evnet.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                          best=min(best, ev[crit]), args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
                if ema is not None:
                    ck["raw"] = net.state_dict()
                torch.save(ck, run / "last.pt")
                if ev[crit] < best:
                    best = ev[crit]
                    torch.save(ck, run / "best.pt")
                save_previews(evnet, va, preview_keys, device, run / "previews" / f"{step:06d}.jpg")
            if step >= a.steps:
                break
    logf.close()
    print(f"끝. 가장 좋은 검증 결과 오차 {best:.2f} → {run / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
