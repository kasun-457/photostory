"""3-6 학습 모델(보정 지도 · 부분 생성형)을 앱 사진에 적용 (학습설계 3-6).

학습 때와 **똑같이** 자르고 입력을 만든다 (training/crop_pairs.py · training/dataset.py와 같은 값).
같은지는 tests/test_learned_map.py가 확인한다. 판매 프로그램에는 training/이 들어가지 않으므로 여기에 따로 둔다.

흐름 (steps/learned.py):
  1. build_input: 지금 사진에서 얼굴 폭 384px로 머리~어깨를 잘라(1408×1728) 1/2로 줄이고, 얼굴 부위·영역 마스크를 그린다.
  2. 모델 → 지도 (1/2 조각 해상도): 유동화 dx·dy(px) · 피부 비율 · 톤 배율(log) · 메움 로짓.
  3. part_strengths: 부위별 강도를 지도에 곱할 강도 지도로 (유동화는 눈·눈썹·코·입·얼굴형·목·머리카락으로 나눔).
  4. apply_maps: 사진 해상도에서 같은 식으로 적용 (training/model.apply_maps와 같은 식):
       결과 x = 원본(x + 강도·flow(x)) × exp(강도·gain(x)), 그 위에 + (강도·alpha)·(S1 − t)
     배치(affine)는 앱에서는 쓰지 않는다 (규격 배치는 규칙 단계가 함).
     유동화는 사람 영역(조금 넓힘) 안으로 제한한다 (v1 미리보기에서 배경에 띠가 생겼음).
  5. fill_holes: 메움 자리를 부분 생성형으로 채운다. 눈·눈썹·입술은 채우지 않고, 큰 덩어리(머리 윤곽 띠)는 버린다 (inp2와 같은 규칙).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .measure.regions import face_w

# ---- 학습과 같은 값 (training/crop_pairs.py, training/dataset.py, training/inpaint_data.py)
FW = 384
CROP_W, CROP_H = 1408, 1728
TOP_MARGIN = 1.0
MAP_W, MAP_H = CROP_W // 2, CROP_H // 2
PART_GROUPS = (("얼굴윤곽",), ("왼눈", "오른눈"), ("왼눈썹", "오른눈썹"), ("입술",),
               ("코아래", "콧대"), ("왼턱선_선", "오른턱선_선"))
LINES = {"콧대", "왼턱선_선", "오른턱선_선"}
MASKS = ("person", "hair", "face_skin", "body_skin", "clothes")
N_AUX = len(PART_GROUPS) + len(MASKS) + 1
KEEP_PARTS = ("왼눈", "오른눈", "왼눈썹", "오른눈썹", "입술")
PART_GROW = 9            # 조각 px
MAX_COMP = 6000          # 조각 px
FILL_GROW = 3            # 조각 px
PATCH = 256
SNAP_K = 1.0 / 1200      # snapshot1 배율 = 얼굴 폭 / 1200 (학습: 384/1200/2, 1/2 조각)

# ---- 앱에서 정한 값
PERSON_GROW = 0.08       # 유동화를 허용할 사람 영역 넓힘 (얼굴 폭 배수)
BAND = 256               # 한 번에 처리할 줄 수 (원본 해상도에서 메모리를 아끼려고)


@dataclass
class CropBox:
    """사진 px → 조각 px: u = (x − x0)·s."""
    s: float
    x0: float
    y0: float

    def matrix(self) -> np.ndarray:
        return np.array([[self.s, 0, -self.x0 * self.s], [0, self.s, -self.y0 * self.s]], np.float64)

    def to_crop(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return (p - (self.x0, self.y0)) * self.s

    def frame_rect(self, shape) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        x1, y1 = self.x0 + CROP_W / self.s, self.y0 + CROP_H / self.s
        return (max(0, int(np.floor(self.x0))), max(0, int(np.floor(self.y0))),
                min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1))))

    def key(self) -> tuple:
        return (round(self.s, 6), round(self.x0, 2), round(self.y0, 2))


def crop_box(points: dict) -> CropBox:
    fw = face_w(points)
    s = FW / fw
    cx = (points["왼눈_바깥꼭짓점"][0] + points["오른눈_바깥꼭짓점"][0]) / 2
    return CropBox(s, cx - CROP_W / 2 / s, points["이마_위"][1] - TOP_MARGIN * fw)


def warp_crop(img: np.ndarray, box: CropBox, border=cv2.BORDER_REPLICATE) -> np.ndarray:
    """training/crop_pairs.warp_crop과 같은 방법 (줄일 때는 먼저 영역 평균)."""
    s, x0, y0 = box.s, box.x0, box.y0
    m = box.matrix()
    if s < 1:
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        sx, sy = small.shape[1] / w, small.shape[0] / h
        m = np.array([[s / sx, 0, -x0 * s], [0, s / sy, -y0 * s]], np.float64)
        img = small
    return cv2.warpAffine(img, m, (CROP_W, CROP_H), flags=cv2.INTER_LINEAR, borderMode=border)


def render_parts(regions: dict, scale: float = 0.5) -> np.ndarray:
    """training/dataset.render_parts와 같음. regions는 조각 px."""
    out = np.zeros((len(PART_GROUPS), MAP_H, MAP_W), np.float32)
    for i, group in enumerate(PART_GROUPS):
        m = np.zeros((MAP_H, MAP_W), np.uint8)
        for name in group:
            if name not in regions:
                continue
            p = np.round(np.asarray(regions[name]) * scale).astype(np.int32).reshape(-1, 1, 2)
            if name in LINES:
                cv2.polylines(m, [p], False, 255, 3, cv2.LINE_AA)
            else:
                cv2.fillPoly(m, [p], 255, cv2.LINE_AA)
        out[i] = m / 255.0
    return out


def to_u8(m: np.ndarray | None) -> np.ndarray | None:
    return None if m is None else np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)


@dataclass
class MapInput:
    box: CropBox
    rgb: np.ndarray                     # (MAP_H, MAP_W, 3) float32 0~1
    aux: np.ndarray                     # (N_AUX, MAP_H, MAP_W) float32
    regions: dict[str, np.ndarray]      # 조각 px
    masks: dict[str, np.ndarray] = field(default_factory=dict)   # 1/2 조각, float32 0~1 (person·hair·valid)


def build_input(image: np.ndarray, points: dict, regions: dict,
                segment: Callable[[np.ndarray], object]) -> MapInput:
    """image: 지금 사진 RGB uint8 (수평 맞춘 뒤). points·regions: 같은 좌표. segment: 사람 영역 분할 (조각에 다시 돌림, 학습과 같게)."""
    box = crop_box(points)
    co = warp_crop(image, box)
    valid = warp_crop(np.full(image.shape[:2], 255, np.uint8), box, border=cv2.BORDER_CONSTANT)
    seg = segment(co)
    masks = {n: to_u8(getattr(seg, n, None)) for n in MASKS}
    regs = {n: box.to_crop(v).astype(np.float32) for n, v in regions.items()
            if n in {x for g in PART_GROUPS for x in g} and len(v)}
    half = lambda m: cv2.resize(m, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)  # noqa: E731
    aux = np.zeros((N_AUX, MAP_H, MAP_W), np.float32)
    aux[:len(PART_GROUPS)] = render_parts(regs)
    for i, n in enumerate(MASKS):
        if masks[n] is not None:
            aux[len(PART_GROUPS) + i] = half(masks[n]) / 255.0
    aux[-1] = half(valid) / 255.0
    rgb = half(co).astype(np.float32) / 255.0
    keep = {"person": aux[len(PART_GROUPS)], "hair": aux[len(PART_GROUPS) + 1], "valid": aux[-1]}
    return MapInput(box, rgb, aux, regs, keep)


# ---------------------------------------------------------------- 강도 지도

def _poly(shape, pts, closed=True, thick=1) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    p = np.round(np.asarray(pts)).astype(np.int32).reshape(-1, 1, 2)
    if closed:
        cv2.fillPoly(m, [p], 255, cv2.LINE_AA)
    else:
        cv2.polylines(m, [p], False, 255, max(1, int(thick)), cv2.LINE_AA)
    return m


def _soft(m: np.ndarray, grow: float, sigma: float) -> np.ndarray:
    r = max(0, int(round(grow)))
    if r:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    f = m.astype(np.float32) / 255.0
    return cv2.GaussianBlur(f, (0, 0), sigma) if sigma > 0.3 else f


@dataclass
class Strengths:
    flow: np.ndarray       # (MAP_H, MAP_W)
    tone: np.ndarray
    skin: np.ndarray
    hair_fill: float
    skin_fill: float


def part_strengths(inp: MapInput, st: dict[str, float]) -> Strengths:
    """부위별 강도 (session.PARTS) → 1/2 조각 해상도 강도 지도.
    유동화: 턱 위는 머리카락, 턱 아래는 목·어깨를 바탕으로, 얼굴형·코·입·눈썹·눈 순서로 덮어쓴다."""
    g = lambda k: float(st.get(k, 1.0))  # noqa: E731
    shape = (MAP_H, MAP_W)
    r = {n: np.asarray(v, np.float64) * 0.5 for n, v in inp.regions.items()}
    face = r.get("얼굴윤곽")
    fw = float(np.ptp(face[:, 0])) if face is not None else FW / 2
    sig = max(1.0, 0.03 * fw)
    ys = np.arange(MAP_H, dtype=np.float32)[:, None]
    if face is not None:
        chin, fh = float(face[:, 1].max()), float(np.ptp(face[:, 1]))
        below = np.clip((ys - chin) / max(0.15 * fh, 1), 0, 1)
    else:
        below = np.zeros((MAP_H, 1), np.float32)
    flow = np.broadcast_to(g("hair") * (1 - below) + g("neck") * below, shape).astype(np.float32).copy()
    layers = []
    if face is not None:
        layers.append(("jaw", _soft(_poly(shape, face), 0, sig)))
    nose = np.zeros(shape, np.uint8)
    if "코아래" in r:
        nose |= _poly(shape, r["코아래"])
    if "콧대" in r:
        nose |= _poly(shape, r["콧대"], closed=False, thick=0.12 * fw)
    if nose.any():
        layers.append(("nose", _soft(nose, 0.03 * fw, sig)))
    for part, names, grow in (("mouth", ("입술",), 0.05), ("brows", ("왼눈썹", "오른눈썹"), 0.05),
                              ("eyes", ("왼눈", "오른눈"), 0.08)):
        m = np.zeros(shape, np.uint8)
        for n in names:
            if n in r:
                m |= _poly(shape, r[n])
        if m.any():
            layers.append((part, _soft(m, grow * fw, sig)))
    for part, w in layers:
        flow = flow * (1 - w) + g(part) * w
    hair = cv2.GaussianBlur(inp.masks["hair"], (0, 0), sig)
    tone = (g("tone") * (1 - hair) + g("hair") * hair).astype(np.float32)
    skin = np.full(shape, g("skin"), np.float32)
    # 유동화·톤·피부는 사람 영역(조금 넓힘) 안에서만 (학습 손실도 사람 영역만 봄)
    person = (inp.masks["person"] > 0.5).astype(np.uint8) * 255
    allow = _soft(person, PERSON_GROW * fw, 2 * sig) * inp.masks["valid"]
    fallow = allow * (1 - inp.masks["protect"]) if "protect" in inp.masks else allow   # 안경 띠 (glasses_protect)
    # 눈 안(눈동자·흰자)은 밝히거나 스냅숏을 섞지 않는다: 눈동자가 흐려짐 (3-7 성현님 확인). 수정본은 눈동자를 또렷하게 둠
    eye = np.zeros(shape, np.uint8)
    for n in ("왼눈", "오른눈"):
        if n in r:
            eye |= _poly(shape, r[n])
    keep = allow * (1 - _soft(eye, 0.01 * fw, 0.01 * fw)) if eye.any() else allow
    return Strengths(flow * fallow, tone * keep, skin * keep, g("hair"), g("skin"))


GLASS_MIN = 0.004         # 안경으로 볼 장식 넓이 (얼굴 폭² 대비). 분할 모델은 가는 테를 조각조각만 잡는다


def glasses_protect(acc: np.ndarray | None, inp: MapInput) -> np.ndarray | None:
    """안경을 쓴 사진이면 안경 띠(눈 높이, 얼굴 폭)에서 유동화를 멈출 지도 (1/2 조각, 0~1), 아니면 None.
    학습 데이터에서 안경 손님은 손실에서 빠져 모델이 안경을 모른다 → 테 일부만 밀려 끊어진다 (3-7 평가).
    분할 모델의 '장식'은 가는 테를 조각만 잡으므로 '안경을 썼는지'만 보고, 지키는 곳은 띠 전체로 한다.
    피부·톤은 그대로 둔다 (테가 흐려지지는 않았음)."""
    if acc is None or "왼눈" not in inp.regions or "오른눈" not in inp.regions or "얼굴윤곽" not in inp.regions:
        return None
    a8 = acc if acc.dtype == np.uint8 else to_u8(acc)
    m = cv2.resize(warp_crop(a8, inp.box, border=cv2.BORDER_CONSTANT), (MAP_W, MAP_H), interpolation=cv2.INTER_AREA) > 127
    face = np.asarray(inp.regions["얼굴윤곽"], np.float64) * 0.5
    fw = float(np.ptp(face[:, 0]))
    ey = float(np.concatenate([inp.regions["왼눈"], inp.regions["오른눈"]])[:, 1].mean()) * 0.5
    band = np.zeros_like(m)
    y0, y1 = int(max(0, ey - 0.35 * fw)), int(min(MAP_H, ey + 0.35 * fw))
    x0, x1 = int(max(0, face[:, 0].min() - 0.1 * fw)), int(min(MAP_W, face[:, 0].max() + 0.1 * fw))
    band[y0:y1, x0:x1] = True
    if (m & band).sum() < GLASS_MIN * fw * fw:
        return None
    zone = np.zeros((MAP_H, MAP_W), np.uint8)
    zone[int(max(0, ey - 0.3 * fw)):int(min(MAP_H, ey + 0.3 * fw)), x0:x1] = 255
    return _soft(zone, 0, 0.05 * fw).astype(np.float32)


# ---------------------------------------------------------------- 사진에 적용

def _half_coords(box: CropBox, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """사진 px → 1/2 조각 px (영역 평균으로 2배 줄인 화소 중심에 맞춤)."""
    u = ((xs - box.x0) * box.s + 0.5) / 2 - 0.5
    v = ((ys - box.y0) * box.s + 0.5) / 2 - 0.5
    return u.astype(np.float32), v.astype(np.float32)


def _sample(m: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return cv2.remap(m, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@dataclass
class Applied:
    image: np.ndarray
    masks: list[np.ndarray | None]
    mean_flow_px: float


def apply_maps(image: np.ndarray, box: CropBox, maps: dict, stg: Strengths, k_face: float,
               masks: list[np.ndarray | None] = ()) -> Applied:
    """image: RGB uint8 (사진 해상도). maps: 모델 출력 (flow (2,H,W) px, alpha (1,H,W), gain (3,H,W) log).
    masks: 이미지와 같이 옮길 마스크들 (사람·머리카락·피부 …)."""
    to_frame = 2.0 / box.s                                    # 1/2 조각 px → 사진 px
    fx_h = (maps["flow"][0] * stg.flow).astype(np.float32)
    fy_h = (maps["flow"][1] * stg.flow).astype(np.float32)
    gain_h = [(maps["gain"][c] * stg.tone).astype(np.float32) for c in range(3)]
    alpha_h = np.clip(maps["alpha"][0] * stg.skin, 0, 1).astype(np.float32)
    x0, y0, x1, y1 = box.frame_rect(image.shape)
    out = image.copy()
    outm = [None if m is None else m.copy() for m in masks]
    if x1 <= x0 or y1 <= y0:
        return Applied(out, outm, 0.0)
    # 스냅숏 1: 피부 비율이 있는 곳만 (사진 해상도에서, 학습처럼 노이즈 없이)
    s1, s1_off = None, (0, 0)
    ys_a, xs_a = np.nonzero(alpha_h > 0.01)
    if len(xs_a):
        maxf = float(np.abs(np.stack([fx_h, fy_h])).max()) * to_frame
        pad = int(maxf + 60 * k_face + 8)           # 스냅숏의 흐림 범위(가이드 px × 얼굴 배율) + 유동화
        bx0 = int(box.x0 + (2 * xs_a.min()) / box.s) - pad
        by0 = int(box.y0 + (2 * ys_a.min()) / box.s) - pad
        bx1 = int(box.x0 + (2 * xs_a.max() + 2) / box.s) + pad
        by1 = int(box.y0 + (2 * ys_a.max() + 2) / box.s) + pad
        bx0, by0 = max(0, bx0), max(0, by0)
        bx1, by1 = min(image.shape[1], bx1), min(image.shape[0], by1)
        from ..steps.skin import snapshot1
        s1 = snapshot1(image[by0:by1, bx0:bx1], k_face, 0.0).astype(np.float32)
        s1_off = (bx0, by0)
    xs = np.arange(x0, x1, dtype=np.float32)
    mags = []
    for yb in range(y0, y1, BAND):
        ye = min(y1, yb + BAND)
        X, Y = np.meshgrid(xs, np.arange(yb, ye, dtype=np.float32))
        u, v = _half_coords(box, X, Y)
        dx, dy = _sample(fx_h, u, v) * to_frame, _sample(fy_h, u, v) * to_frame
        mags.append(float(np.abs(dx).mean() + np.abs(dy).mean()))
        mx, my = X + dx, Y + dy
        t = cv2.remap(image, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        gmul = np.stack([np.exp(_sample(gc, u, v)) for gc in gain_h], -1)
        a = _sample(alpha_h, u, v)[..., None]
        t *= gmul
        if s1 is not None and a.max() > 0:
            sw = cv2.remap(s1, mx - s1_off[0], my - s1_off[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            t = t + a * (sw * gmul - t)
        out[yb:ye, x0:x1] = np.clip(t + 0.5, 0, 255).astype(np.uint8)
        for i, m in enumerate(masks):
            if m is not None:
                outm[i][yb:ye, x0:x1] = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Applied(out, outm, float(np.mean(mags)) if mags else 0.0)


def forward_points(pts: np.ndarray, box: CropBox, maps: dict, stg: Strengths, iters: int = 4) -> np.ndarray:
    """점을 유동화를 따라 앞으로 옮긴다: 결과 위치 q는 q + flow(q) = p 를 푼다."""
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    if not len(p):
        return p
    to_frame = 2.0 / box.s
    fx_h = (maps["flow"][0] * stg.flow).astype(np.float32)
    fy_h = (maps["flow"][1] * stg.flow).astype(np.float32)
    q = p.copy()
    for _ in range(iters):
        u, v = _half_coords(box, q[:, 0:1], q[:, 1:2])
        q = p - np.concatenate([_sample(fx_h, u, v), _sample(fy_h, u, v)], 1) * to_frame
    return q


# ---------------------------------------------------------------- 메움 (부분 생성형)

def parts_mask(regions: dict, names=KEEP_PARTS, grow: int = PART_GROW) -> np.ndarray:
    """조각 해상도 (training/inpaint_data.parts_mask와 같음)."""
    m = np.zeros((CROP_H, CROP_W), np.uint8)
    for n in names:
        if n in regions:
            cv2.fillPoly(m, [np.round(np.asarray(regions[n])).astype(np.int32).reshape(-1, 1, 2)], 1)
    return cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8)) if grow else m


def limit_fill(fill: np.ndarray, keep: np.ndarray | None, max_comp: int) -> np.ndarray:
    f = fill & ~(keep > 0) if keep is not None else fill.copy()
    if max_comp:
        n, lab, st, _ = cv2.connectedComponentsWithStats(f.astype(np.uint8), connectivity=8)
        ok = np.zeros(n, bool)
        ok[1:] = st[1:, cv2.CC_STAT_AREA] <= max_comp
        f = ok[lab]
    return f


def fill_mask(inp: MapInput, maps: dict, stg: Strengths) -> np.ndarray:
    """조각 해상도 bool 구멍 (넓힌 뒤). 머리카락 쪽은 머리카락 강도, 나머지는 피부 강도가 0이면 뺌."""
    prob = 1 / (1 + np.exp(-maps["fill"][0]))
    f = (prob > 0.5) & (inp.masks["person"] > 0.5) & (inp.masks["valid"] > 0.5)
    hair = inp.masks["hair"] > 0.5
    if stg.hair_fill <= 0:
        f &= ~hair
    if stg.skin_fill <= 0:
        f &= hair
    full = cv2.resize(f.astype(np.uint8), (CROP_W, CROP_H), interpolation=cv2.INTER_NEAREST) > 0
    full = limit_fill(full, parts_mask(inp.regions), MAX_COMP)
    return cv2.dilate(full.astype(np.uint8), np.ones((2 * FILL_GROW + 1,) * 2, np.uint8)) > 0


def patch_origins(hole: np.ndarray, patch: int = PATCH, margin: int = 16) -> list[tuple[int, int]]:
    """구멍을 모두 덮는 patch×patch 조각들의 왼쪽 위 (조각 px). 가까운 구멍은 한 조각에 함께 넣고
    (이미 고른 조각 안쪽(margin)에 들어가면 새로 만들지 않음), 큰 덩어리는 겹쳐서 여러 장."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    h, w = hole.shape
    out: list[tuple[int, int]] = []
    step = patch - 2 * margin

    def covered(x, y, bw, bh):
        return any(ox + margin <= x and oy + margin <= y and x + bw <= ox + patch - margin
                   and y + bh <= oy + patch - margin for ox, oy in out)

    for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1:          # 큰 덩어리부터
        x, y, bw, bh = (int(v) for v in st[i, :4])
        if covered(x, y, bw, bh):
            continue
        nx, ny = max(1, -(-bw // step)), max(1, -(-bh // step))
        for j in range(ny):
            for k in range(nx):
                cx = x + (k + 0.5) * bw / nx
                cy = y + (j + 0.5) * bh / ny
                o = (int(np.clip(round(cx - patch / 2), 0, w - patch)), int(np.clip(round(cy - patch / 2), 0, h - patch)))
                if o not in out:
                    out.append(o)
    return out


def fill_holes(image: np.ndarray, box: CropBox, hole: np.ndarray,
               inpaint: Callable[[np.ndarray, np.ndarray], np.ndarray], batch: int = 8,
               cache: dict | None = None, skin: np.ndarray | None = None,
               texture: bool = True) -> tuple[np.ndarray, int]:
    """image: 지도를 적용한 사진 (uint8). hole: 조각 해상도 bool. 조각에서 채운 뒤 사진 해상도로 되돌려 구멍 자리에만 섞는다.
    cache: 조각 위치 → 모델 출력. 주면 있는 것은 다시 계산하지 않는다 (모양 강도만 바꿨을 때 빠르게).
    texture: 사진 해상도에서 옆 피부의 결을 얹는다 (_texture). skin: 사진 해상도 피부 마스크 (결 가져올 곳 고르기)."""
    origins = patch_origins(hole)
    if not origins:
        return image, 0
    crop = warp_crop(image, box).astype(np.float32) / 255
    filled = crop.copy()
    hm = hole.astype(np.float32)
    cache = {} if cache is None else cache
    todo = [o for o in origins if o not in cache]
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        img = np.stack([crop[y:y + PATCH, x:x + PATCH].transpose(2, 0, 1) for x, y in chunk])
        msk = np.stack([hm[y:y + PATCH, x:x + PATCH][None] for x, y in chunk])
        for o, r in zip(chunk, inpaint(img.astype(np.float32), msk.astype(np.float32))):
            cache[o] = r
    for x, y in origins:
        o, m = cache[(x, y)], hm[y:y + PATCH, x:x + PATCH, None]
        sl = np.s_[y:y + PATCH, x:x + PATCH]
        filled[sl] = filled[sl] * (1 - m) + o.transpose(1, 2, 0) * m
    # 사진 해상도로: 구멍이 있는 곳 둘레만
    ys, xs = np.nonzero(hole)
    inv = 1 / box.s
    fx0 = max(0, int(box.x0 + xs.min() * inv) - 4)
    fy0 = max(0, int(box.y0 + ys.min() * inv) - 4)
    fx1 = min(image.shape[1], int(box.x0 + (xs.max() + 1) * inv) + 4)
    fy1 = min(image.shape[0], int(box.y0 + (ys.max() + 1) * inv) + 4)
    if fx1 <= fx0 or fy1 <= fy0:
        return image, 0
    X, Y = np.meshgrid(np.arange(fx0, fx1, dtype=np.float32), np.arange(fy0, fy1, dtype=np.float32))
    U, V = ((X - box.x0) * box.s).astype(np.float32), ((Y - box.y0) * box.s).astype(np.float32)
    soft = cv2.GaussianBlur(hm, (0, 0), 1.0)
    m = cv2.remap(soft, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
    f = cv2.remap(filled, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * 255
    out = image.copy()
    reg = out[fy0:fy1, fx0:fx1].astype(np.float32)
    if texture:
        f = f + _texture(image, (fx0, fy0, fx1, fy1), m[..., 0], max(1.0, 0.75 * inv), skin)
    out[fy0:fy1, fx0:fx1] = np.clip(reg * (1 - m) + f * m + 0.5, 0, 255).astype(np.uint8)
    n = cv2.connectedComponents(hole.astype(np.uint8))[0] - 1
    return out, n


TEX_DIRS = ((1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (0, -1))   # 같은 높이 옆 피부부터


def _texture(image: np.ndarray, rect, m: np.ndarray, sigma: float, skin: np.ndarray | None) -> np.ndarray:
    """메운 자리의 피부 결 (복구 브러시처럼): 채우기는 조각 해상도라 원본 해상도에서는 결이 없다.
    구멍마다 가까운 구멍 아닌 곳(피부/머리카락 여부가 같은 곳)의 고주파를 가져와 얹는다. 반환: rect 크기 float (h,w,3)."""
    fx0, fy0, fx1, fy1 = rect
    H, W = image.shape[:2]
    tex = np.zeros((fy1 - fy0, fx1 - fx0, 3), np.float32)
    hole = (m > 0.05).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    pad = int(3 * sigma) + 2
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in st[i, :4])
        ax, ay = fx0 + x, fy0 + y
        sel = lab[y:y + bh, x:x + bw] == i
        want = float(skin[ay:ay + bh, ax:ax + bw][sel].mean()) if skin is not None else 0.0
        best = None
        for mult in (1.2, 1.8, 2.6):
            d = int(mult * max(bw, bh)) + 6
            for ux, uy in TEX_DIRS:
                sx, sy = ax + ux * d, ay + uy * d
                if sx - pad < 0 or sy - pad < 0 or sx + bw + pad > W or sy + bh + pad > H:
                    continue
                # 구멍과 겹치면 안 됨 (구멍은 모두 rect 안에 있다)
                ox0, oy0 = max(sx, fx0), max(sy, fy0)
                ox1, oy1 = min(sx + bw, fx1), min(sy + bh, fy1)
                if ox1 > ox0 and oy1 > oy0 and hole[oy0 - fy0:oy1 - fy0, ox0 - fx0:ox1 - fx0].any():
                    continue
                if skin is not None and abs(float(skin[sy:sy + bh, sx:sx + bw][sel].mean()) - want) > 0.25:
                    continue
                best = (sx, sy)
                break
            if best:
                break
        if best is None:
            continue
        sx, sy = best
        src = image[sy - pad:sy + bh + pad, sx - pad:sx + bw + pad].astype(np.float32)
        hp = (src - cv2.GaussianBlur(src, (0, 0), sigma))[pad:-pad, pad:-pad]
        tex[y:y + bh, x:x + bw][sel] += hp[sel]
    return tex
