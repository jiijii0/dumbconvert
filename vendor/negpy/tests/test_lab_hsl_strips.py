"""The colour mixer runs a large picture in row strips on threads: the bits are those of one pass."""

import numpy as np

from negpy.features.lab import logic

HUE = (-0.15, -0.19, -0.28, -0.13, -0.07, -0.2, -0.07, -0.2)
SAT = (0.08, 0.03, -0.07, -0.18, 0.12, 0.08, -0.05, 0.11)
LUM = (0.1, 0.0, -0.1, 0.0, 0.2, 0.0, 0.0, -0.3)


def test_strips_give_the_bits_of_one_pass(monkeypatch):
    img = (np.random.default_rng(3).random((301, 257, 3), dtype=np.float32) ** 2.2).astype(np.float32)
    monkeypatch.setattr(logic, "_HSL_STRIP_PIXELS", 4096)      # many strips on a small picture
    monkeypatch.setattr(logic.os, "cpu_count", lambda: 7)
    whole = logic._hsl_rows(img, *(np.asarray(v, dtype=np.float32) for v in (HUE, SAT, LUM)))
    strips = logic.apply_hsl(img, HUE, SAT, LUM)
    assert strips.dtype == np.float32 and strips.flags.c_contiguous
    np.testing.assert_array_equal(strips, whole)


def test_a_small_picture_takes_one_pass(monkeypatch):
    img = np.full((40, 30, 3), 0.3, dtype=np.float32)
    img[..., 0] = 0.6

    def no_threads(*_a, **_k):
        raise AssertionError("a small picture started threads")
    monkeypatch.setattr(logic, "ThreadPoolExecutor", no_threads)
    out = logic.apply_hsl(img, HUE, SAT, LUM)
    assert out.shape == img.shape and not np.array_equal(out, img)
