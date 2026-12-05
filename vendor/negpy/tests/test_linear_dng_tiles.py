"""A tiled LinearRaw DNG (lossless JPEG tiles, as Fujifilm's Pixel Shift Combiner writes) decodes
through decode_linear_dng_tiles to LibRaw's own output, without LibRaw decoding the file."""

import numpy as np
import pytest
import rawpy
import tifffile

from negpy.infrastructure.loaders import rawpy_loader
from negpy.services.rendering import image_processor as ipm

_BLACK = 1024


def _rationals(values, den=10000):
    out = []
    for v in values:
        out += [int(round(v * den)), den]
    return tuple(out)


def _write_dng(path, compression=7, white=65535, illuminant=21, make="FUJIFILM", extra=()):
    """70x90 LinearRaw RGB in 32x48 tiles (a partial tile on each edge), with a black level and an
    as-shot white balance. One photosite under black, one that clips after a gain."""
    data = np.random.RandomState(5).randint(300, 30000, size=(70, 90, 3)).astype(np.uint16)
    data[0, 0] = 100
    data[1, 1] = 65000
    tags = [
        (50706, 1, 4, (1, 4, 0, 0), True),  # DNGVersion
        (50708, 2, 0, "Test Camera", True),  # UniqueCameraModel
        (271, 2, 0, make, True),
        (272, 2, 0, "X-T5", True),
        (50714, 5, 3, _rationals((_BLACK,) * 3, 1), False),  # BlackLevel
        (50717, 4, 3, (white,) * 3, False),  # WhiteLevel
        (50721, 10, 9, _rationals((1.18, -0.536, -0.114, -0.425, 1.216, 0.234, -0.051, 0.11, 0.585)), True),  # ColorMatrix1
        (50778, 3, 1, illuminant, True),  # CalibrationIlluminant1
        (50728, 5, 3, _rationals((0.7926, 1.0, 0.4421), 1000000), True),  # AsShotNeutral
        *extra,
    ]
    kwargs = {"compression": 7, "compressionargs": {"lossless": True, "bitspersample": 16}} if compression == 7 else {}
    tifffile.imwrite(path, data, photometric=34892, planarconfig="contig", tile=(32, 48), extratags=tags, subfiletype=0, **kwargs)
    return str(path)


@pytest.fixture
def dng(tmp_path):
    return _write_dng(tmp_path / "pixel_shift.dng")


def _libraw_decode(monkeypatch, path, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(ipm, "tiled_linear_dng", lambda _path: None)
        return ipm.ImageProcessor()._decode_sensor_rgb(path, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"linear_raw": False},
        {"linear_raw": True},
        {"linear_raw": False, "wb_override": [1.9, 1.0, 1.4]},
        {"linear_raw": False, "wb_override": [0.8, 1.0, 1.5]},
    ],
)
def test_tiles_decode_as_libraw(monkeypatch, dng, kwargs):
    tiles, meta = ipm.ImageProcessor()._decode_sensor_rgb(dng, **kwargs)
    libraw, libraw_meta = _libraw_decode(monkeypatch, dng, **kwargs)
    np.testing.assert_array_equal(tiles, libraw)
    assert meta["cam_xyz"] == libraw_meta["cam_xyz"]
    assert meta["camera_wb"] == libraw_meta["camera_wb"]


def test_an_unknown_camera_takes_the_matrix_libraw_takes(monkeypatch, tmp_path):
    """LibRaw takes a known camera's matrix from its own table: the colour comes from LibRaw."""
    path = _write_dng(tmp_path / "unknown.dng", illuminant=17, make="Nobody")
    tiles, meta = ipm.ImageProcessor()._decode_sensor_rgb(path, linear_raw=False)
    libraw, libraw_meta = _libraw_decode(monkeypatch, path, linear_raw=False)
    np.testing.assert_array_equal(tiles, libraw)
    assert meta["cam_xyz"] == libraw_meta["cam_xyz"]


def test_a_fast_decode_averages_each_2x2_block(monkeypatch, dng):
    tiles, _ = ipm.ImageProcessor()._decode_sensor_rgb(dng, linear_raw=False, fast=True)
    libraw, _ = _libraw_decode(monkeypatch, dng, linear_raw=False)
    blocks = libraw.astype(np.float32).reshape(35, 2, 45, 2, 3).mean(axis=(1, 3))
    assert tiles.shape == (35, 45, 3)
    np.testing.assert_array_equal(tiles, np.rint(blocks).astype(np.uint16))


def test_libraw_does_not_decode_the_file(monkeypatch, dng):
    def unpacked(*_args, **_kwargs):
        raise AssertionError("LibRaw decoded the file")

    monkeypatch.setattr(ipm, "get_best_demosaic_algorithm", unpacked)
    monkeypatch.setattr(ipm, "camera_wb_multipliers", unpacked)
    ipm.ImageProcessor()._decode_sensor_rgb(dng, linear_raw=False, fast=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"compression": 1},
        {"white": 60000},
        {"extra": [(50712, 3, 4, (0, 1000, 30000, 65535), False)]},  # LinearizationTable
        {"extra": [(50727, 5, 3, _rationals((1.0, 0.9, 1.0)), True)]},  # AnalogBalance
    ],
)
def test_other_dngs_stay_with_libraw(tmp_path, kwargs):
    assert rawpy_loader.tiled_linear_dng(_write_dng(tmp_path / "other.dng", **kwargs)) is None


def test_a_highlight_mode_stays_with_libraw(monkeypatch, dng):
    called = []
    monkeypatch.setattr(ipm, "decode_linear_dng_tiles", lambda *a, **k: called.append(1))
    ipm.ImageProcessor()._decode_sensor_rgb(dng, linear_raw=False, highlight_mode=2)
    assert not called
    with rawpy.imread(dng) as raw:  # the file itself is one LibRaw reads
        assert raw.raw_type == rawpy.RawType.Stack
