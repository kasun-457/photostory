"""3-6 학습 모델 → ONNX (판매 프로그램은 ONNX 파일과 어댑터만 쓴다, 학습설계 0-3).

사용:
  py -3.12 -m training.export_onnx --map C:/photostory_data/runs/v1/best.pt --inpaint C:/photostory_data/runs/inp2/best.pt
  py -3.12 -m training.export_onnx --map C:/photostory_data/runs/v5e/best.pt --version v5e --note "설명"
      # 앱 설정에서 고를 수 있는 버전: 보정 지도만 learned/v5e/correction_map.onnx + info.json
결과 (기본 photostory/models/files/, git 밖):
  correction_map.onnx   입력 rgb (1,3,864,704) 0~1, aux (1,12,864,704)  → flow (1,2,…) alpha (1,1,…) gain (1,3,…) fill (1,1,…) 로짓
  inpaint.onnx          입력 img (N,3,256,256) 0~1, mask (N,1,256,256)   → 채운 사진 (N,3,256,256) 0~1
  learned_models.json   어느 학습 결과에서 왔는지, sha256, 내보낼 때 잰 torch↔ONNX 차이

부분 생성형의 푸리에 층은 ONNX 내보내기가 복소수를 못 다뤄서, 내보낼 때만 같은 계산을 실수 행렬 곱(DFT)으로 바꾼다.
그래서 inpaint.onnx는 256×256 고정이다 (학습도 256 조각).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .inpaint_model import FourierUnit, InpaintNet
from .model import build

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "photostory" / "models" / "files"
MAP_H, MAP_W = 864, 704
PATCH = 256


class MapWrap(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rgb, aux):
        o = self.net(rgb, aux)
        return o["flow"], o["alpha"], o["gain"], o["fill"]


def dft_mats(n: int, m: int | None = None):
    """ortho DFT 행렬 (실수부, 허수부). m개 주파수만 (rfft는 n//2+1)."""
    m = n if m is None else m
    k = torch.arange(m, dtype=torch.float64)[:, None]
    t = torch.arange(n, dtype=torch.float64)[None, :]
    ang = -2 * math.pi * k * t / n
    s = 1 / math.sqrt(n)
    return (torch.cos(ang) * s).float(), (torch.sin(ang) * s).float()


class DFTFourierUnit(torch.nn.Module):
    """FourierUnit과 같은 계산 (rfft2 → 1×1 합성곱 → irfft2)을 고정 크기 행렬 곱으로."""

    def __init__(self, fu: FourierUnit, h: int, w: int):
        super().__init__()
        self.conv, self.norm, self.h, self.w = fu.conv, fu.norm, h, w
        wr = w // 2 + 1
        hc, hs = dft_mats(h)                     # (h, h)
        wc, ws = dft_mats(w, wr)                 # (wr, w)
        self.register_buffer("hc", hc)
        self.register_buffer("hs", hs)
        self.register_buffer("wc", wc.t().contiguous())     # (w, wr)
        self.register_buffer("ws", ws.t().contiguous())
        # 역변환 (irfft: 가운데가 아닌 주파수는 두 번 셈)
        k = torch.arange(wr, dtype=torch.float64)[:, None]
        t = torch.arange(w, dtype=torch.float64)[None, :]
        ang = 2 * math.pi * k * t / w
        cnt = torch.full((wr, 1), 2.0, dtype=torch.float64)
        cnt[0] = 1
        if w % 2 == 0:
            cnt[-1] = 1
        self.register_buffer("iwc", (torch.cos(ang) * cnt / math.sqrt(w)).float())   # (wr, w)
        self.register_buffer("iws", (-torch.sin(ang) * cnt / math.sqrt(w)).float())
        hk = torch.arange(h, dtype=torch.float64)[:, None]
        ht = torch.arange(h, dtype=torch.float64)[None, :]
        hang = 2 * math.pi * hk * ht / h
        self.register_buffer("ihc", (torch.cos(hang) / math.sqrt(h)).float())          # (h, h)
        self.register_buffer("ihs", (torch.sin(hang) / math.sqrt(h)).float())

    def forward(self, x):
        x = x.float()
        # 너비 방향 rfft: (…, h, w) @ (w, wr)
        ar, ai = x @ self.wc, x @ self.ws
        # 높이 방향 fft: (h, h) @ (…, h, wr)
        re = self.hc @ ar - self.hs @ ai
        im = self.hc @ ai + self.hs @ ar
        y = F.silu(self.norm(self.conv(torch.cat([re, im], 1))))
        re, im = y.chunk(2, 1)
        # 높이 방향 ifft
        br = self.ihc @ re - self.ihs @ im
        bi = self.ihc @ im + self.ihs @ re
        # 너비 방향 irfft (실수부만): Re(Σ X_k e^{+i..}) = Σ (Xr cos − Xi sin)
        return br @ self.iwc + bi @ self.iws


def mid_size(net: InpaintNet, patch: int) -> tuple[int, int]:
    """푸리에 층에 들어가는 크기 (내림 합성곱 패딩 때문에 patch/8이 아님: 256 → 33)."""
    seen = []
    hk = net.mid[0].fu.register_forward_hook(lambda m, i, o: seen.append(tuple(i[0].shape[-2:])))
    with torch.no_grad():
        net(torch.zeros(1, 3, patch, patch), torch.zeros(1, 1, patch, patch))
    hk.remove()
    return seen[0]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export_map(ck_path: Path, out: Path) -> dict:
    import onnxruntime as ort
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = build(ck.get("args"), checkpoint=False).eval()     # v4: 해 입력은 YEAR_APP(최신)으로 고정해 내보냄
    net.load_state_dict(ck["model"])
    wrap = MapWrap(net).eval()
    g = torch.Generator().manual_seed(0)
    rgb = torch.rand(1, 3, MAP_H, MAP_W, generator=g)
    aux = (torch.rand(1, 12, MAP_H, MAP_W, generator=g) > 0.5).float()
    torch.onnx.export(wrap, (rgb, aux), str(out), input_names=["rgb", "aux"],
                      output_names=["flow", "alpha", "gain", "fill"], opset_version=17, dynamo=False)
    with torch.no_grad():
        ref = wrap(rgb, aux)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    got = sess.run(None, {"rgb": rgb.numpy(), "aux": aux.numpy()})
    sec = time.perf_counter() - t0
    diff = {n: float(np.abs(a - b.numpy()).max()) for n, a, b in zip(("flow", "alpha", "gain", "fill"), got, ref)}
    return dict(file=out.name, source=str(ck_path), step=ck.get("step"), best=ck.get("best"),
                args=ck.get("args"), max_abs_diff=diff, cpu_seconds=round(sec, 2), sha256=sha256(out))


def export_inpaint(ck_path: Path, out: Path) -> dict:
    import onnxruntime as ort
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = InpaintNet().eval()
    net.load_state_dict(ck["model"])
    g = torch.Generator().manual_seed(0)
    img = torch.rand(2, 3, PATCH, PATCH, generator=g)
    mask = torch.zeros(2, 1, PATCH, PATCH)
    mask[:, :, 80:170, 60:200] = 1
    with torch.no_grad():
        ref = net(img, mask)
    mh, mw = mid_size(net, PATCH)
    for blk in net.mid:
        blk.fu = DFTFourierUnit(blk.fu, mh, mw)
    net.eval()
    with torch.no_grad():
        same = float((net(img, mask) - ref).abs().max())      # 행렬 곱으로 바꿔도 같은지
    torch.onnx.export(net, (img, mask), str(out), input_names=["img", "mask"], output_names=["out"],
                      opset_version=17, dynamic_axes={"img": {0: "n"}, "mask": {0: "n"}, "out": {0: "n"}},
                      dynamo=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    got = sess.run(None, {"img": img.numpy(), "mask": mask.numpy()})[0]
    sec = time.perf_counter() - t0
    return dict(file=out.name, source=str(ck_path), step=ck.get("step"), best=ck.get("best"),
                dft_vs_fft=same, max_abs_diff=float(np.abs(got - ref.numpy()).max()),
                cpu_seconds_2_patches=round(sec, 2), sha256=sha256(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--inpaint", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--version", default="", help="버전 이름. 주면 보정 지도만 learned/{이름}/에 (앱 설정에서 고르는 버전)")
    ap.add_argument("--note", default="", help="버전 설명 (앱 설정 목록에 보임)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.version:
        d = a.out / "learned" / a.version
        d.mkdir(parents=True, exist_ok=True)
        info = {"name": a.version, "note": a.note, **export_map(a.map, d / "correction_map.onnx"),
                "exported": time.strftime("%Y-%m-%d %H:%M")}
        (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), "utf-8")
        print(a.version, info["max_abs_diff"])
        return 0
    if a.inpaint is None:
        ap.error("--inpaint가 필요합니다 (--version 없이 기본 모델을 만들 때)")
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"correction_map": export_map(a.map, a.out / "correction_map.onnx"),
            "inpaint": export_inpaint(a.inpaint, a.out / "inpaint.onnx"),
            "exported": time.strftime("%Y-%m-%d %H:%M")}
    (a.out / "learned_models.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), "utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
