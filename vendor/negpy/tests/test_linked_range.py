"""linked_range: every channel spans the widest channel's range from its own film base."""

from negpy.features.exposure.normalization import LogNegativeBounds, link_channel_ranges, luma_source_bounds, resolve_bounds_detailed
from negpy.features.process.models import ProcessConfig

# A redscale negative: red spans 1.2 of density, blue (the layer that barely formed) 0.2.
_REDSCALE = LogNegativeBounds((-1.4, -1.1, -0.9), (-0.2, -0.4, -0.7))


def _t(b: LogNegativeBounds) -> tuple:
    return tuple(round(v, 9) for v in b.floors), tuple(round(v, 9) for v in b.ceils)


def test_each_channel_keeps_its_base_and_takes_the_widest_range():
    floors, ceils = _t(link_channel_ranges(_REDSCALE))
    assert ceils == (-0.2, -0.4, -0.7)
    assert floors == (-1.4, -1.6, -1.9)


def test_the_render_bounds_are_linked_and_the_stored_base_is_not():
    final, base = resolve_bounds_detailed(ProcessConfig(linked_range=True), lambda: _REDSCALE)
    assert _t(final) == _t(link_channel_ranges(_REDSCALE))
    assert _t(base) == _t(_REDSCALE)


def test_a_roll_baseline_is_linked_too():
    p = ProcessConfig(linked_range=True, use_luma_average=True, use_color_average=True,
                      locked_floors=_REDSCALE.floors, locked_ceils=_REDSCALE.ceils)
    final, _ = resolve_bounds_detailed(p, lambda: _REDSCALE)
    assert _t(final) == _t(link_channel_ranges(_REDSCALE))
    assert _t(luma_source_bounds(p, _REDSCALE)) == _t(final)


def test_off_by_default():
    final, _ = resolve_bounds_detailed(ProcessConfig(), lambda: _REDSCALE)
    assert _t(final) == _t(_REDSCALE)
    assert _t(luma_source_bounds(ProcessConfig(), _REDSCALE)) == _t(_REDSCALE)
