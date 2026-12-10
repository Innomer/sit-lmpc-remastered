import json
import numpy as np

from sit_lmpc.planners.memory_tags import MemoryTagger


def lap(memory_shift=None, speed=4.0, steps=200, length=40.0, turn=1.0):
    s = np.linspace(0.0, length * 0.999, steps)
    states = np.zeros((steps, 7))
    states[:, 3] = speed
    states[:, 5] = turn
    memory = np.zeros((steps, 4))
    if memory_shift is not None:
        lo, hi, value = memory_shift
        memory[(s >= lo) & (s < hi), 0] = value
    return s, states, memory


def stretch_index(tagger):
    return lambda s: tagger.index(s)


def record(s, speed, turn=1.0):
    rows = np.zeros((len(s), 8))
    rows[:, 0] = s
    rows[:, 3] = speed
    rows[:, 5] = turn
    return rows


def ready_tagger():
    tagger = MemoryTagger(40.0, 4.0, 10, threshold=1.0, lag_steps=0, reference_laps=2)
    for _ in range(2):
        tagger.finish_attempt(*lap(), success=True, learned=True)
        tagger.assign(None)
    return tagger


def test_reference_laps_and_warmup_give_no_tags():
    tagger = MemoryTagger(40.0, 4.0, 10, lag_steps=0, reference_laps=2)
    assert tagger.finish_attempt(*lap(), success=True, learned=False) is None
    assert tagger.finish_attempt(*lap(), success=True, learned=True) is None
    assert not tagger.ready()
    assert tagger.finish_attempt(*lap(), success=False, learned=True, crashed=False) is None
    assert tagger.finish_attempt(*lap(), success=True, learned=True) is None
    assert tagger.ready()


def test_changed_place_is_flagged_only_there():
    tagger = ready_tagger()
    tags = tagger.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    assert np.all(tags[4] > 1.0)
    assert np.nanmax(np.delete(tags, 4)) < 1.0
    assert tagger.changed.tolist() == [i == 4 for i in range(10)]


def test_normal_pass_clears_a_flag():
    tagger = ready_tagger()
    tagger.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    tagger.finish_attempt(*lap(), success=True, learned=True)
    assert not tagger.changed.any()


def test_crash_marks_place_and_the_one_before_with_a_speed_cap():
    tagger = ready_tagger()
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    assert tagger.changed[4] and tagger.changed[3]
    assert np.isclose(tagger.crash_caps[4], 0.95 * 4.4)
    assert np.isclose(tagger.crash_caps[3], 0.95 * 4.4)
    assert tagger.history[-1]["limits"][4] == round(0.95 * 4.4, 2)


def test_mask_keeps_matching_laps_and_caps_speed():
    tagger = ready_tagger()
    s = np.linspace(0.0, 39.9, 200)
    old = record(s, 4.6)
    tagger.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    tagger.assign(old)
    new = record(s, 4.1)
    tagger.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    tagger.assign(new)
    keep = tagger.mask([old, new], stretch_index(tagger))
    assert not keep[0, 4] and keep[1, 4]
    assert keep[:, 0].all()
    assert np.isclose(tagger.caps[4], 4.1)
    assert np.isinf(np.delete(tagger.caps, 4)).all()


def test_mask_falls_back_to_all_laps_without_a_match():
    tagger = ready_tagger()
    s = np.linspace(0.0, 39.9, 200)
    old = record(s, 4.6)
    tagger.records[id(old)] = (old, np.zeros(10, bool))
    tagger.changed[4] = True
    keep = tagger.mask([old], stretch_index(tagger))
    assert keep.all()
    assert np.isinf(tagger.caps[4])


def test_crash_cap_stays_after_a_normal_pass():
    tagger = ready_tagger()
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    tagger.finish_attempt(*lap(), success=True, learned=True)
    tagger.mask([record(s, 4.0)], stretch_index(tagger))
    assert not tagger.changed[4]
    assert np.isclose(tagger.caps[4], 0.95 * 4.4)


def test_planner_failure_is_not_a_crash():
    tagger = ready_tagger()
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True, crashed=False)
    assert np.isinf(tagger.crash_caps).all()
    assert tagger.pending is None


def crash_at(tagger, speed):
    s, states, memory = lap(speed=speed)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)


def test_every_crash_lowers_the_limit_further():
    tagger = ready_tagger()
    crash_at(tagger, 4.4)
    crash_at(tagger, 3.5)
    assert np.isclose(tagger.crash_caps[4], 0.95 * 3.5)
    crash_at(tagger, 4.0)
    assert np.isclose(tagger.crash_caps[4], 0.95 * 3.5)
    for _ in range(6):
        tagger.finish_attempt(*lap(), success=True, learned=True)
    assert np.isclose(tagger.crash_caps[4], 0.95 * 3.5)


def test_planner_cost_is_always_present_with_tagging():
    import jax.numpy as jnp
    from types import SimpleNamespace
    from sit_lmpc.planners.lmppi import LMPPI
    tagger = MemoryTagger(40.0, 4.0, 10)
    frenet = jnp.zeros((5, 3, 7)).at[..., 3].set(4.0).at[..., 5].set(1.0).at[..., 0].set(17.0)
    cost = LMPPI.memory_cap_cost(None, frenet, SimpleNamespace(memory_tagger=tagger))
    assert cost.shape == (5, 3) and float(cost.max()) == 0.0
    caps = tagger.caps.copy()
    caps[4] = 3.5
    tagger.set_caps(caps)
    cost = LMPPI.memory_cap_cost(None, frenet, SimpleNamespace(memory_tagger=tagger))
    assert np.isclose(float(cost.min()), 0.5)
    caps = tagger.caps.copy()
    caps[4] = 2.0
    tagger.set_caps(caps)
    cost = LMPPI.memory_cap_cost(None, frenet, SimpleNamespace(memory_tagger=tagger))
    assert np.isclose(float(cost.min()), 1.0)
    assert LMPPI.memory_cap_cost(None, frenet, SimpleNamespace(memory_tagger=None)) is None


def test_limits_are_sideways_acceleration():
    tagger = ready_tagger()
    s, states, memory = lap(speed=3.0, turn=2.0)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    assert np.isclose(tagger.crash_caps[4], 0.95 * 6.0)
    tagger.caps[4] = 5.0
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    assert np.isclose(tagger.crash_caps[4], 0.95 * 5.0)
    grid = np.linspace(0.0, 39.9, 200)
    straight = record(grid, 5.0, turn=0.0)
    tagger.records[id(straight)] = (straight, tagger.changed.copy())
    tagger.mask([straight], stretch_index(tagger))
    assert np.isclose(tagger.caps[4], 0.0)


def test_mask_is_cached_until_an_attempt_ends():
    tagger = ready_tagger()
    grid = np.linspace(0.0, 39.9, 200)
    one = record(grid, 4.0)
    tagger.changed[4] = True
    first = tagger.mask([one], stretch_index(tagger))
    assert tagger.mask([one], stretch_index(tagger)) is first
    tagger.finish_attempt(*lap(), success=True, learned=True)
    assert tagger.mask([one], stretch_index(tagger)) is not first


def test_crash_right_after_entering_a_stretch_still_sets_a_limit():
    tagger = ready_tagger()
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 16.3)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    assert np.isfinite(tagger.crash_caps[4])
    assert tagger.history[-1]["crash"][1] is not None
    json.dumps(tagger.history, allow_nan=False)


def test_snapshot_and_restore_keep_tags_limits_and_records():
    tagger = ready_tagger()
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 18.5)
    tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True)
    tagger.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    first = record(s, 4.0)
    tagger.assign(first)
    second = record(s, 3.0)
    tagger.assign(second)
    state, arrays = tagger.snapshot([first, second])
    json.dumps(state, allow_nan=False)
    saved = {name: np.load(_roundtrip(value)) for name, value in arrays.items()}
    copies = [first.copy(), second.copy()]
    restored = MemoryTagger(40.0, 4.0, 10, threshold=1.0, lag_steps=0, reference_laps=2)
    restored.restore(state, saved, copies)
    assert restored.ready()
    assert restored.changed.tolist() == tagger.changed.tolist()
    assert np.array_equal(restored.crash_caps, tagger.crash_caps)
    assert restored.history == tagger.history
    assert restored.record_changed(copies[1]).tolist() == tagger.record_changed(second).tolist()
    assert restored.record_changed(copies[1])[4]
    tags = restored.finish_attempt(*lap((16.0, 20.0, 2.0)), success=True, learned=True)
    assert tags is not None and tags[4] > 1.0


def _roundtrip(value):
    import io
    buffer = io.BytesIO()
    np.save(buffer, value)
    buffer.seek(0)
    return buffer


def test_crash_sets_a_limit_before_any_reference_lap():
    tagger = MemoryTagger(40.0, 4.0, 10, lag_steps=0, reference_laps=3)
    s, states, memory = lap(speed=4.4)
    stop = np.searchsorted(s, 18.5)
    tags = tagger.finish_attempt(s[:stop], states[:stop], memory[:stop], success=False, learned=True, crashed=True)
    assert tags is not None
    assert not tagger.ready()
    assert np.isclose(tagger.crash_caps[4], 0.95 * 4.4)
    assert tagger.changed[4] and tagger.changed[3]
    assert tagger.history[-1]["ready"] is False
    tagger.mask([record(s, 4.0)], stretch_index(tagger))
    assert np.isclose(tagger.caps[4], 0.95 * 4.4)
    tagger.finish_attempt(s[:stop], states[:stop] * [1, 1, 1, 0.9, 1, 1, 1], memory[:stop], success=False,
                          learned=True, crashed=True)
    assert tagger.crash_caps[4] < 0.95 * 4.4
