import numpy as np
import pytest

from ariadne_nav.core.safezone import CircleShrinkSchedule, NoShrinkSchedule

ZCFG = {
    "initial_radius_frac": 0.45, "radius_ratio": 0.6, "stages": 3,
    "wait_ticks": 10, "shrink_ticks": 10, "outside_damage": [1.0, 2.0, 4.0],
}


@pytest.fixture
def zone():
    return CircleShrinkSchedule((64, 64), ZCFG, np.random.default_rng(1))


def test_next_circle_is_inside_current(zone):
    for t in (0, 25, 45):
        assert not (zone.next_mask(t) & ~zone.current_mask(t)).any()


def test_circle_stays_during_wait_and_shrinks_after(zone):
    assert np.array_equal(zone.current_mask(0), zone.current_mask(9))
    assert zone.current_mask(15).sum() < zone.current_mask(9).sum()
    assert zone.current_mask(19).sum() < zone.current_mask(15).sum()


def test_mask_never_grows(zone):
    previous = zone.current_mask(0)
    for t in range(1, zone.end_tick + 1):
        mask = zone.current_mask(t)
        assert mask.sum() <= previous.sum()
        previous = mask.copy()


def test_stage_and_damage_increase(zone):
    assert [zone.stage(t) for t in (0, 19, 20, 40, 60, 500)] == [0, 0, 1, 2, 3, 3]
    assert [zone.outside_damage(t) for t in (0, 20, 40, 60)] == [1.0, 2.0, 4.0, 4.0]


def test_future_is_only_what_comes_after_next(zone):
    assert len(zone.future_masks(0)) == 2
    assert len(zone.future_masks(20)) == 1
    assert len(zone.future_masks(40)) == 0


def test_last_circle_stays(zone):
    assert np.array_equal(zone.current_mask(zone.end_tick), zone.current_mask(zone.end_tick + 50))
    assert np.array_equal(zone.next_mask(zone.end_tick), zone.current_mask(zone.end_tick))


def test_same_seed_same_circles():
    a = CircleShrinkSchedule((64, 64), ZCFG, np.random.default_rng(3))
    b = CircleShrinkSchedule((64, 64), ZCFG, np.random.default_rng(3))
    assert a.circles == b.circles


def test_no_shrink_schedule_is_safe_everywhere():
    z = NoShrinkSchedule((5, 5))
    assert z.current_mask(100).all() and z.outside_damage(100) == 0.0
