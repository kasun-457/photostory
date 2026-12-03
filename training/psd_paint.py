"""2단계: 수정과정.psd의 작업 단계 레이어로 '성현님이 실제로 칠한 곳'(메움 정답)을 뽑는다.

수정과정.psd는 레이어 하나하나가 작업 단계마다 통째로 남긴 사진이다 (맨 아래 '배경' = 원본, 맨 위 = 최종).
앞뒤 단계를 비교하면 그 단계가 한 일을 나눌 수 있다:
  - 유동화: 광학 흐름으로 설명되는 움직임
  - 칠한 곳(복구 브러시·도장·생성형 채우기·잔머리 정리): 움직임으로 설명되지 않는 좁은 곳  ← 이것을 모은다
  - 전체 밝기·배경: 넓게 고르게 바뀜 → 칠한 곳에서 뺀다 (넓은 단계는 건너뜀, 배경은 사람 영역 밖이라 뺌)
  - 닷징·버닝 붓질: 밝기만 바뀌고 결은 그대로 → 결(고주파)이 바뀐 곳만 칠한 곳으로 본다
지금 메움 정답(extract_targets)은 원본↔최종 한 번에 '설명되지 않는 곳'이라 유동화가 어긋난 테두리(옷깃·귀·턱선)가
섞였다. 단계별로 보면 유동화가 작아(대개 몇 px) 흐름 잔차가 깨끗하다.

결과 (작업 폴더, git 밖):
  psd_paint/{key}.npz   paint (조각 해상도 1408×1728, 0/255), stages (단계별 통계)
  psd_paint.csv         key, 상태, 단계 수, 칠한 넓이 …
사용:
  py -3.12 -m training.psd_paint --limit 4 --preview     # 시험 (미리보기 psd_paint/_preview)
  py -3.12 -m training.psd_paint --workers 3             # 전체 (이어서 하기 됨)
원본 폴더는 읽기만 한다 (safety).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .crop_pairs import CROP_H, CROP_W, load_npz, warp_crop
from .safety import DEFAULT_SOURCE, DEFAULT_WORK, check_output

PAINT_T = 10.0          # 흐름으로 되돌린 뒤 남은 차이(0~255)가 이보다 크면 칠한 곳
MIN_AREA = 24           # 조각 px². 더 작은 점은 버림 (JPEG·흐름 잡음)
WIDE_STAGE = 0.06       # 사람 영역의 이 비율보다 넓게 바뀐 단계는 전체 보정(밝기·톤)으로 보고 칠한 곳에서 뺌
PERSON_GROW = 24        # 조각 px. 잔머리 정리가 사람 영역 바로 밖까지 가므로 조금 넓힘
FLOW_DOWN = 2           # 흐름은 조각 1/2 해상도에서
HP_SIGMA = 3.0          # 조각 px. 결(고주파) 나누는 흐림
HP_T = 4.0              # 결 차이(0~255)가 이보다 커야 칠한 곳
INNER = 30              # 조각 px. 넓은 단계인지는 사람 안쪽(테두리 30px 뺌)만 보고 가린다 (배경 밝히기·테두리 정리 빼고)
WIDE_PAINT_T, WIDE_HP_T = 20.0, 12.0   # 넓은 단계 안에서도 또렷이 칠한 곳(잔머리·옷 테두리 정리)은 문턱을 높여 모은다
WIDE_OPEN = 5           # 조각 px. 넓은 단계에선 톤이 바뀌며 생긴 가는 윤곽선을 이만큼 열어 지운다
WIDE_MIN_AREA = 80
FEATURE_GROW = 12       # 조각 px. 눈·눈썹·입술은 메움이 아니라 다듬기(눈썹 그리기·입술·눈동자)라 따로 모은다
FEATURES = ("왼눈", "오른눈", "왼눈썹", "오른눈썹", "입술")


def layers_of(psd_path: Path, size: tuple[int, int]) -> list[tuple[str, np.ndarray]]:
    """픽셀 레이어를 아래→위 순서로, 캔버스 크기 RGB로 (숨긴 레이어도 그 화소 그대로)."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    W, H = psd.size
    if (W, H) != size:
        raise ValueError(f"PSD 크기 {W}×{H} ≠ 원본 {size[0]}×{size[1]}")
    out = []
    for l in psd:
        if l.kind != "pixel":
            continue
        pil = l.topil()
        if pil is None:
            continue
        arr = np.asarray(pil.convert("RGB"))
        canvas = np.full((H, W, 3), 255, np.uint8)
        sx0, sy0, dx0, dy0 = max(0, -l.left), max(0, -l.top), max(0, l.left), max(0, l.top)
        hh, ww = min(arr.shape[0] - sy0, H - dy0), min(arr.shape[1] - sx0, W - dx0)
        if hh > 0 and ww > 0:
            canvas[dy0:dy0 + hh, dx0:dx0 + ww] = arr[sy0:sy0 + hh, sx0:sx0 + ww]
        out.append((l.name, canvas))
    return out


def stage_paint(prev: np.ndarray, cur: np.ndarray, region: np.ndarray, inner: np.ndarray) -> tuple[np.ndarray, dict]:
    """조각 해상도 두 단계 → (칠한 곳 bool, 통계). region: 볼 곳 (사람 영역 넓힌 것), inner: 사람 안쪽 bool."""
    h, w = prev.shape[:2]
    small = lambda x: cv2.resize(x, (w // FLOW_DOWN, h // FLOW_DOWN), interpolation=cv2.INTER_AREA)  # noqa: E731
    pg, cg = cv2.cvtColor(small(prev), cv2.COLOR_RGB2GRAY), cv2.cvtColor(small(cur), cv2.COLOR_RGB2GRAY)
    fl = cv2.calcOpticalFlowFarneback(cg, pg, None, 0.5, 4, 15, 5, 5, 1.2, 0)      # cur 화소가 prev 어디서 왔나
    fl = cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR) * FLOW_DOWN
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    back = cv2.remap(prev, X + fl[..., 0], Y + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    res = np.abs(cur.astype(np.int16) - back.astype(np.int16)).max(2).astype(np.float32)
    res = cv2.GaussianBlur(res, (0, 0), 1.0)
    # 결(고주파)이 바뀐 곳만 칠한 것으로: 닷징·버닝 붓질(콧대 하이라이트 등)은 밝기만 바꾸고 결은 그대로라 뺀다
    hp = lambda x: x.astype(np.float32) - cv2.GaussianBlur(x.astype(np.float32), (0, 0), HP_SIGMA)  # noqa: E731
    res_hp = cv2.GaussianBlur(np.abs(hp(cur) - hp(back)).max(2), (0, 0), 2.0)
    raw = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(2) > 3
    changed = float(raw[inner].mean()) if inner.any() else 0.0
    mag = np.linalg.norm(fl, axis=2)
    st = {"changed": round(changed, 4), "flow_mean": round(float(mag[region].mean()), 2) if region.any() else 0.0,
          "flow_max": round(float(np.percentile(mag[region], 99.5)), 1) if region.any() else 0.0}
    wide = changed > WIDE_STAGE
    if wide and float((res_hp[inner] > 8).mean()) > 0.05:     # 결이 통째로 바뀜 (다른 장 사진·피부 전체): 칠한 곳 없음
        st["kind"] = "통째"
        return np.zeros((h, w), bool), st
    # 넓게 바뀐 단계(피부 스냅숏 칠하기·전체 밝기·톤)는 잡음이 많으니 또렷한 곳만 (잔머리·옷 테두리 정리)
    pt, ht, op, ma = (WIDE_PAINT_T, WIDE_HP_T, WIDE_OPEN, WIDE_MIN_AREA) if wide else (PAINT_T, HP_T, 2, MIN_AREA)
    p = (res > pt) & (res_hp > ht) & region
    p = cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_OPEN, np.ones((op, op), np.uint8))
    p = cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, cs, _ = cv2.connectedComponentsWithStats(p, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = cs[1:, cv2.CC_STAT_AREA] >= ma
    p = keep[lab]
    kind = "칠함" if p.any() else ("유동화" if st["flow_max"] > 2 else "거의 없음")
    st.update(kind=("넓음+" if wide else "") + kind, paint=int(p.sum()))
    return p, st


def process(row: dict, src: Path, work: Path, preview: bool) -> dict:
    t0 = time.perf_counter()
    key = row["key"]
    out = {"key": key, "status": "ok"}
    stem = row["retouched"].rsplit("_", 1)[0]
    psd_path = src / row["folder"] / f"{stem}_수정과정.psd"
    if not psd_path.exists():
        cand = [x for x in (src / row["folder"]).iterdir() if x.name.endswith("_수정과정.psd")]
        if not cand:
            return {**out, "status": "PSD 없음"}
        psd_path = cand[0]
    try:
        layers = layers_of(psd_path, (int(row["width"]), int(row["height"])))
    except Exception as e:      # noqa: BLE001
        return {**out, "status": f"PSD 못 읽음: {type(e).__name__}: {str(e)[:60]}"}
    s, x0, y0 = float(row["scale"]), float(row["x0"]), float(row["y0"])
    crops = [(n, warp_crop(im, s, x0, y0)) for n, im in layers]
    del layers
    meta = load_npz(work / "crops" / f"{key}.npz")
    person = meta["masks"].get("person")
    if person is None:
        return {**out, "status": "사람 영역 없음"}
    person = cv2.resize(person, (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR) > 127
    region = cv2.dilate(person.astype(np.uint8), np.ones((2 * PERSON_GROW + 1,) * 2, np.uint8)) > 0
    inner = cv2.erode(person.astype(np.uint8), np.ones((2 * INNER + 1,) * 2, np.uint8)) > 0
    feat = np.zeros((CROP_H, CROP_W), np.uint8)
    for n in FEATURES:
        if n in meta["regions"]:
            cv2.fillPoly(feat, [np.round(np.asarray(meta["regions"][n])).astype(np.int32).reshape(-1, 1, 2)], 1)
    feat = cv2.dilate(feat, np.ones((2 * FEATURE_GROW + 1,) * 2, np.uint8)) > 0
    o = cv2.cvtColor(cv2.imread(str(work / "crops" / f"{key}_o.jpg")), cv2.COLOR_BGR2RGB)
    base_diff = float(np.abs(crops[0][1].astype(np.int16) - o.astype(np.int16)).mean())
    out["base_diff"] = round(base_diff, 2)
    if base_diff > 6:                         # 맨 아래 레이어가 원본이 아님
        return {**out, "status": f"맨 아래가 원본과 다름 ({base_diff:.1f})"}
    paint = np.zeros((CROP_H, CROP_W), bool)
    stages = []
    for (pn, prev), (cn, cur) in zip(crops, crops[1:]):
        p, st = stage_paint(prev, cur, region, inner)
        st["name"] = cn
        stages.append(st)
        paint |= p
    feature = paint & feat                    # 눈·눈썹·입술 다듬기 (메움 아님, 따로 둠)
    paint &= ~feat
    out.update(stages=len(stages), paint_px=int(paint.sum()), paint_frac=round(float(paint[person].mean()), 4),
               feature_px=int(feature.sum()), kinds="/".join(st["kind"] for st in stages))
    np.savez_compressed(work / "psd_paint" / f"{key}.npz", paint=(paint * 255).astype(np.uint8),
                        feature=(feature * 255).astype(np.uint8), stages=np.array([str(st) for st in stages]))
    if preview:
        r = cv2.cvtColor(cv2.imread(str(work / "crops" / f"{key}_r.jpg")), cv2.COLOR_BGR2RGB)
        ov = o.copy()
        ov[paint] = (0.4 * ov[paint] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        ov[feature] = (0.4 * ov[feature] + 0.6 * np.array([0, 90, 255])).astype(np.uint8)
        sheet = np.hstack([cv2.resize(x, (CROP_W // 2, CROP_H // 2), interpolation=cv2.INTER_AREA) for x in (o, ov, r)])
        cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
            str(work / "psd_paint" / "_preview" / f"{key}.jpg"))
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


FIELDS = ["key", "status", "base_diff", "stages", "paint_px", "paint_frac", "feature_px", "kinds", "seconds"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path(os.environ.get("PHOTOSTORY_SRC", DEFAULT_SOURCE)))
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args(argv)
    work = check_output(a.work, (a.src,))
    (work / "psd_paint" / "_preview").mkdir(parents=True, exist_ok=True)
    idx = {(r["folder"], r["original"]): r for r in csv.DictReader(open(work / "index.csv", encoding="utf-8-sig"))}
    rows = []
    for c in csv.DictReader(open(work / "crops.csv", encoding="utf-8-sig")):
        i = idx.get((c["folder"], c["original"]))
        if c["status"] == "ok" and i is not None and i["psd"] == "True":
            rows.append({**c, "width": i["width"], "height": i["height"]})
    man = work / "psd_paint.csv"
    done = set()
    if man.exists():
        done = {r["key"] for r in csv.DictReader(open(man, encoding="utf-8-sig"))}
    todo = [r for r in rows if r["key"] not in done]
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)][:a.limit]
    print(f"PSD 짝 {len(rows)} · 이미 함 {len(done)} · 이번 {len(todo)}", flush=True)
    new = not man.exists()
    with open(man, "a", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new:
            wr.writeheader()
        t0 = time.time()
        if a.workers <= 1:
            it = (process(r, a.src, work, a.preview) for r in todo)
        else:
            ex = ProcessPoolExecutor(a.workers)
            it = (f.result() for f in as_completed([ex.submit(process, r, a.src, work, a.preview) for r in todo]))
        for n, res in enumerate(it, 1):
            wr.writerow(res)
            fh.flush()
            if n % 10 == 0 or n == len(todo) or a.limit:
                print(f"[{n}/{len(todo)}] {res['key']} {res['status']} 칠한 곳 {res.get('paint_frac', '-')} "
                      f"{res.get('kinds', '')} ({(time.time() - t0) / n:.1f}초/장)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
