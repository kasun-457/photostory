"""3-6 앱 연결: 학습 보정 (core/learned_map.py, steps/learned.py)."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from photostory.core import learned_map as LM
from photostory.core.pipeline import Frame, RenderParams
from photostory.models.roles import SegmentResult
from photostory.steps.learned import REPLACES, LearnedMapStep


def test_constants_match_training():
    pytest.importorskip("torch")
    from training import crop_pairs, dataset, inpaint_data
    assert (LM.FW, LM.CROP_W, LM.CROP_H, LM.TOP_MARGIN) == (crop_pairs.FW, crop_pairs.CROP_W, crop_pairs.CROP_H,
                                                             crop_pairs.TOP_MARGIN)
    assert (LM.MAP_H, LM.MAP_W, LM.N_AUX) == (dataset.H, dataset.W, dataset.N_AUX)
    assert LM.PART_GROUPS == dataset.PART_GROUPS and LM.LINES == dataset.LINES and LM.MASKS == dataset.MASKS
    assert (LM.KEEP_PARTS, LM.PART_GROW, LM.MAX_COMP, LM.FILL_GROW) == (
        inpaint_data.KEEP_PARTS, inpaint_data.PART_GROW, inpaint_data.MAX_COMP, inpaint_data.FILL_GROW)


def face_points(cx=500.0, top=300.0, fw=400.0):
    return {"왼눈_바깥꼭짓점": (cx - 0.35 * fw, top + 0.45 * fw), "오른눈_바깥꼭짓점": (cx + 0.35 * fw, top + 0.45 * fw),
            "왼볼_입높이": (cx - fw / 2, top + 0.9 * fw), "오른볼_입높이": (cx + fw / 2, top + 0.9 * fw),
            "이마_위": (cx, top), "왼눈_안쪽꼭짓점": (cx - 0.1 * fw, top + 0.45 * fw),
            "오른눈_안쪽꼭짓점": (cx + 0.1 * fw, top + 0.45 * fw), "턱끝": (cx, top + 1.3 * fw)}


def face_regions(cx=500.0, top=300.0, fw=400.0):
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    face = np.stack([cx + fw / 2 * np.cos(t), top + 0.65 * fw + 0.65 * fw * np.sin(t)], 1)
    eye = lambda x: np.stack([x + 0.08 * fw * np.cos(t[::2]), top + 0.45 * fw + 0.03 * fw * np.sin(t[::2])], 1)  # noqa: E731
    return {"얼굴윤곽": face.astype(np.float32), "왼눈": eye(cx - 0.22 * fw).astype(np.float32),
            "오른눈": eye(cx + 0.22 * fw).astype(np.float32),
            "입술": np.array([[cx - 60, top + 1.0 * fw], [cx + 60, top + 1.0 * fw], [cx, top + 1.08 * fw]], np.float32)}


def test_crop_box_and_render_parts_match_training():
    pytest.importorskip("torch")
    from training import crop_pairs, dataset
    pts = face_points()
    b = LM.crop_box(pts)
    assert np.allclose((b.s, b.x0, b.y0), crop_pairs.crop_box(pts, 0, 0))
    regs = {k: b.to_crop(v) for k, v in face_regions().items()}
    assert np.array_equal(LM.render_parts(regs), dataset.render_parts(regs))
    img = np.random.default_rng(0).integers(0, 255, (1400, 1000, 3), np.uint8)
    assert np.array_equal(LM.warp_crop(img, b), crop_pairs.warp_crop(img, b.s, b.x0, b.y0))


def fake_seg(img):
    h, w = img.shape[:2]
    person = np.zeros((h, w), np.float32)
    person[h // 6:, w // 6: 5 * w // 6] = 1
    hair = np.zeros((h, w), np.float32)
    hair[h // 6: h // 4, w // 4: 3 * w // 4] = 1
    return SegmentResult(person=person, hair=hair, face_skin=person * 0.5, body_skin=None, clothes=None)


def zero_maps():
    return {"flow": np.zeros((2, LM.MAP_H, LM.MAP_W), np.float32), "alpha": np.zeros((1, LM.MAP_H, LM.MAP_W), np.float32),
            "gain": np.zeros((3, LM.MAP_H, LM.MAP_W), np.float32), "fill": np.full((1, LM.MAP_H, LM.MAP_W), -9, np.float32)}


def setup(img_shape=(1400, 1000)):
    img = np.random.default_rng(1).integers(40, 220, img_shape + (3,), np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    pts, regs = face_points(), face_regions()
    inp = LM.build_input(img, pts, regs, fake_seg)
    return img, pts, regs, inp


def test_build_input_shapes():
    _, _, _, inp = setup()
    assert inp.rgb.shape == (LM.MAP_H, LM.MAP_W, 3) and inp.aux.shape == (LM.N_AUX, LM.MAP_H, LM.MAP_W)
    assert inp.aux[0].max() > 0.9 and inp.masks["person"].max() > 0.9


def test_zero_maps_leave_image_unchanged():
    img, pts, _, inp = setup()
    stg = LM.part_strengths(inp, {})
    res = LM.apply_maps(img, inp.box, zero_maps(), stg, 0.3)
    assert np.abs(res.image.astype(int) - img.astype(int)).max() <= 1


def test_gain_and_shift_and_strength():
    img, pts, _, inp = setup()
    m = zero_maps()
    m["gain"][:] = np.log(1.2)
    stg = LM.part_strengths(inp, {})
    res = LM.apply_maps(img, inp.box, m, stg, 0.3)
    cx, cy = 500, 700                     # 사람 영역 안 (얼굴)
    assert abs(res.image[cy, cx].astype(float).mean() / img[cy, cx].astype(float).mean() - 1.2) < 0.05
    st0 = LM.part_strengths(inp, {"tone": 0.0, "hair": 0.0})
    assert np.abs(LM.apply_maps(img, inp.box, m, st0, 0.3).image.astype(int) - img.astype(int)).max() <= 1
    # 1/2 조각 px로 오른쪽 3px 당김 → 사진에서는 3·2/s px 오른쪽 화소를 가져옴
    m = zero_maps()
    m["flow"][0] = 3.0
    res = LM.apply_maps(img, inp.box, m, stg, 0.3)
    d = 3 * 2 / inp.box.s
    want = cv2.remap(img, np.float32([[cx + d]]), np.float32([[cy]]), cv2.INTER_LINEAR)[0, 0]
    assert np.abs(res.image[cy, cx].astype(int) - want.astype(int)).max() <= 3
    q = LM.forward_points(np.array([[cx + d, cy]]), inp.box, m, stg)
    assert np.allclose(q, [[cx, cy]], atol=0.5)


def test_eyes_strength_only_changes_eye_area():
    _, _, regs, inp = setup()
    a = LM.part_strengths(inp, {"eyes": 0.0})
    b = LM.part_strengths(inp, {})
    eye = inp.box.to_crop(regs["왼눈"]).mean(0) * 0.5
    ex, ey = int(eye[0]), int(eye[1])
    assert a.flow[ey, ex] < 0.1 and b.flow[ey, ex] > 0.9
    assert abs(a.flow[ey + 120, ex] - b.flow[ey + 120, ex]) < 1e-3     # 턱 아래는 그대로


def test_fill_excludes_eyes_and_inpaints():
    img, pts, regs, inp = setup()
    m = zero_maps()
    eye = inp.box.to_crop(regs["왼눈"]).mean(0) * 0.5
    ex, ey = int(eye[0]), int(eye[1])
    m["fill"][0, ey - 3:ey + 3, ex - 3:ex + 3] = 9           # 눈 위 (빠져야 함)
    m["fill"][0, ey + 60:ey + 66, ex:ex + 6] = 9              # 볼 (채워야 함)
    stg = LM.part_strengths(inp, {})
    hole = LM.fill_mask(inp, m, stg)
    assert not hole[2 * ey, 2 * ex] and hole[2 * (ey + 62), 2 * (ex + 2)]
    out, n = LM.fill_holes(img, inp.box, hole, lambda x, k: np.full_like(x, 1.0))
    assert n == 1
    inv = 1 / inp.box.s
    fx, fy = int(inp.box.x0 + 2 * (ex + 2) * inv), int(inp.box.y0 + 2 * (ey + 62) * inv)
    assert out[fy, fx].min() > 240 and np.array_equal(out[10, 10], img[10, 10])
    assert not LM.fill_mask(inp, m, LM.part_strengths(inp, {"skin": 0.0})).any()


class FakeCM:
    def __init__(self, maps):
        self.maps = maps
        self.calls = 0
        self.paths = []

    def predict(self, rgb, aux, path=None):
        self.calls += 1
        self.paths.append(path)
        return self.maps

    def inpaint(self, img, mask):
        return np.full_like(img, 1.0)


class FakeHub:
    def __init__(self, cm, versions=()):
        self.cm = cm
        self.versions = set(versions)

    def get(self, role, expected=None):
        return self.cm if role == "correction_map" else SimpleNamespace(segment=fake_seg)

    def file_path(self, role):
        return Path("기본.onnx")

    def learned_path(self, version=""):
        return Path(f"{version}.onnx") if version in self.versions else self.file_path("correction_map")


def test_step_runs_once_per_size_and_moves_masks():
    img, pts, regs, inp = setup()
    m = zero_maps()
    m["flow"][0] = 2.0
    cm = FakeCM(m)
    step = LearnedMapStep()
    step.attach(FakeHub(cm))
    pm = np.zeros(img.shape[:2], np.float32)
    pm[500:900, 400:600] = 1
    frame = Frame(img, dict(pts), pm, None, 1.0, regions=dict(regs))
    analysis = SimpleNamespace(extra={})
    params = RenderParams({"map_mode": "learned"})
    out = step.run(frame.copy(), analysis, params)
    assert cm.calls == 1 and not np.array_equal(out.image, img)
    assert out.outputs["learned_map"]["mean_flow_px"] > 0
    assert out.person_mask[700, 400 - 1] > 0.5           # 사람 마스크도 같이 왼쪽으로 옮겨짐
    assert out.points["이마_위"][0] < pts["이마_위"][0]
    step.run(frame.copy(), analysis, RenderParams({"map_mode": "learned", "strength.skin": 0.5}))
    assert cm.calls == 1                                  # 강도만 바뀌면 모델은 다시 안 돌림
    same = step.run(frame.copy(), analysis, RenderParams({"map_mode": "rule"}))
    assert np.array_equal(same.image, img)


def test_processor_mode_switch(tmp_path):
    from photostory.core.processor import Processor
    from photostory.core.session import Session
    from photostory.core.specs import SpecRegistry
    from photostory.models.hub import ModelHub
    hub = ModelHub(files_dir=tmp_path)
    proc = Processor(hub, SpecRegistry(tmp_path / "specs"))
    s = Session()
    p = proc.params(s)
    assert p.get("map_mode") == "rule" and "learned_map" in p.disabled and "skin" not in p.disabled
    s.map_mode = "learned"
    p = proc.params(s)                                     # 모델 파일이 없음 → 규칙으로
    assert p.get("map_mode") == "fallback" and "skin" not in p.disabled and "learned_map" not in p.disabled
    (tmp_path / "correction_map.onnx").write_bytes(b"x")
    (tmp_path / "inpaint.onnx").write_bytes(b"x")
    pytest.importorskip("onnxruntime")
    p = proc.params(s)
    assert p.get("map_mode") == "learned" and set(REPLACES) <= p.disabled and "learned_map" not in p.disabled


def test_symmetry_overshoot_is_clamped(monkeypatch):
    """학습 보정이 코를 중심선 반대쪽으로 넘겨 옮기면, 코 강도를 0을 지나는 지점까지 줄여 다시 적용한다."""
    import photostory.steps.learned as L
    img, pts, regs, inp = setup()
    cx = pts["이마_위"][0]
    pts = dict(pts, 코밑=(cx + 12.0, 625.0))                      # 원래 오른쪽으로 12px 어긋남
    regs = dict(regs, 코아래=np.array([[cx - 30, 600], [cx + 50, 600], [cx + 50, 650], [cx - 30, 650]], np.float32))
    monkeypatch.setattr(L, "measure_template", lambda f, g: SimpleNamespace(center_x=cx, get=lambda i: None))
    m = zero_maps()
    m["flow"][0] = 36.0 * inp.box.s / 2         # 코 부위가 왼쪽으로 36px → -24px (넘침)
    step = LearnedMapStep()
    step.attach(FakeHub(FakeCM(m)))
    frame = Frame(img, pts, None, None, 1.0, regions=regs)
    only_nose = {f"strength.{k}": 0.0 for k in L.PART_KEYS if k != "nose"}
    out = step.run(frame.copy(), SimpleNamespace(extra={}), RenderParams({"map_mode": "learned", **only_nose}))
    sym = out.outputs["symmetry"]
    assert sym["before"]["코"] == pytest.approx(12, abs=0.1)
    assert abs(sym["after"]["코"]) < 2 and any("코" in s for s in sym["moved"])


def test_glasses_band_stops_flow_only():
    """안경을 쓴 사진(눈 높이 띠에 '장식'): 그 띠에서는 유동화만 멈추고 피부·톤은 그대로. 장식이 없으면 그대로."""
    img, pts, regs, inp = setup()
    assert LM.glasses_protect(None, inp) is None
    acc = np.zeros(img.shape[:2], np.float32)
    assert LM.glasses_protect(acc, inp) is None
    ey = int(regs["왼눈"][:, 1].mean())
    acc[ey - 4:ey + 4, 300:700] = 1                    # 테 조각
    prot = LM.glasses_protect(acc, inp)
    assert prot is not None
    inp.masks["protect"] = prot
    stg = LM.part_strengths(inp, {})
    e = inp.box.to_crop(regs["왼눈"]).mean(0) * 0.5
    ex, ey2 = int(e[0]), int(e[1])
    mid = inp.box.to_crop(np.array([[500.0, ey]], np.float32))[0] * 0.5      # 두 눈 사이 (띠 안, 눈 밖)
    mx, my = int(mid[0]), int(mid[1])
    assert stg.flow[ey2, ex] < 0.05 and stg.flow[my, mx] < 0.05 and stg.skin[my, mx] > 0.9
    assert stg.skin[ey2, ex] < 0.1                     # 눈 안은 스냅숏을 섞지 않음 (눈동자 흐려짐)
    assert stg.flow[ey2 + 150, ex] > 0.9               # 띠 아래(입·턱)는 그대로


def test_step_uses_chosen_version():
    """설정에서 고른 버전의 보정 지도로 돌리고, 버전을 바꾸면 모델을 다시 돌림. 없는 버전이면 기본 + 메모."""
    img, pts, regs, inp = setup()
    cm = FakeCM(zero_maps())
    step = LearnedMapStep()
    step.attach(FakeHub(cm, versions={"v5e", "v1"}))
    frame = Frame(img, dict(pts), None, None, 1.0, regions=dict(regs))
    analysis = SimpleNamespace(extra={})
    step.run(frame.copy(), analysis, RenderParams({"map_mode": "learned", "learned_version": "v5e"}))
    step.run(frame.copy(), analysis, RenderParams({"map_mode": "learned", "learned_version": "v5e"}))
    step.run(frame.copy(), analysis, RenderParams({"map_mode": "learned", "learned_version": "v1"}))
    assert cm.paths == [Path("v5e.onnx"), Path("v1.onnx")]          # 같은 버전은 한 번만
    out = step.run(frame.copy(), analysis, RenderParams({"map_mode": "learned", "learned_version": "v9"}))
    assert cm.paths[-1] == Path("기본.onnx") and any("v9" in n for n in out.notes)
    assert "learned_version" in LearnedMapStep.param_keys


def test_hub_lists_versions(tmp_path):
    import json
    from photostory.models.hub import ModelHub
    for name in ("v1", "v5e", "v5d", "v10", "임시"):
        d = tmp_path / "learned" / name
        d.mkdir(parents=True)
        (d / "correction_map.onnx").write_bytes(b"x")
    (tmp_path / "learned" / "v5e" / "info.json").write_text(json.dumps({"note": "가장 좋음"}), "utf-8")
    (tmp_path / "learned" / "빈폴더").mkdir()
    hub = ModelHub(files_dir=tmp_path)
    vs = hub.learned_versions()
    assert [v["name"] for v in vs] == ["v10", "v5e", "v5d", "v1", "임시"]
    assert vs[1]["note"] == "가장 좋음"
    assert hub.learned_path("v5d") == tmp_path / "learned" / "v5d" / "correction_map.onnx"
    assert hub.learned_path("없음") == hub.learned_path("") == tmp_path / "correction_map.onnx"


def test_processor_passes_version_only_when_learned(tmp_path):
    from photostory.core.processor import Processor
    from photostory.core.session import Session
    from photostory.core.specs import SpecRegistry
    from photostory.models.hub import ModelHub
    proc = Processor(ModelHub(files_dir=tmp_path), SpecRegistry(tmp_path / "specs"))
    s = Session(learned_version="v5e")
    assert proc.params(s).get("learned_version") == ""          # 규칙 방식이면 버전은 결과에 안 닿음
    (tmp_path / "correction_map.onnx").write_bytes(b"x")
    (tmp_path / "inpaint.onnx").write_bytes(b"x")
    pytest.importorskip("onnxruntime")
    s.map_mode = "learned"
    assert proc.params(s).get("learned_version") == "v5e"
