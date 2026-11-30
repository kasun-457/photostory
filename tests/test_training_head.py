"""머리 변환 (보정 지도 v3) 도구 테스트."""
import numpy as np

from training.head_transform import fit_similarity, head_weight, similarity_field


def test_fit_recovers_similarity():
    h, w, c = 120, 100, (50.0, 55.0)
    s = np.array([0.012, -0.02, 1.5, -0.7])
    flow = similarity_field(s, c, h, w)
    m = np.zeros((h, w), np.uint8)
    m[30:80, 25:75] = 1
    assert np.allclose(fit_similarity(flow, m, c), s, atol=1e-6)


def test_head_weight_fades_below_chin():
    wgt = head_weight(100, 10, chin=50, face_h=40, fade=0.5)
    assert wgt[49, 0] == 1 and wgt[70, 0] == 0 and 0 < wgt[60, 0] < 1
    assert similarity_field(np.array([0, 0, 2.0, 0]), (5, 5), 100, 10, wgt)[90].sum() == 0
