"""Lap-based safe sets and complete, padded hull constraints."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
import time
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import ConvexHull, QhullError


@struct.dataclass
class Hull:
    equations: jax.Array
    mask: jax.Array


@jax.jit
def hull_distance(states, hull):
    # GPU default matmul may truncate float32 inputs to TF32. Geometry gates
    # need full input precision near the relaxation threshold; this is still
    # float32 when configured, not a switch to float64 or different hull buckets.
    distances = jnp.matmul(
        states, hull.equations[:, :-1].T, precision=jax.lax.Precision.HIGHEST
    ) + hull.equations[:, -1]
    distances = jnp.where(hull.mask, distances, -jnp.inf)
    return jnp.maximum(jnp.max(distances, axis=-1), 0.0)


@partial(jax.jit, static_argnames=("block_size",))
def blocked_hull_distance(states, hull, block_size):
    """One dispatch for all particle queries, with bounded matrix workspace."""
    size = len(states)
    padding = (-size) % block_size
    blocks = jnp.pad(states, ((0, padding), (0, 0))).reshape(-1, block_size, 5)
    distances = jax.lax.map(lambda block: hull_distance(block, hull), blocks)
    return distances.reshape(-1)[:size]


def build_hull(points, bucket=10, dtype=None):
    if len(points) < points.shape[1] + 1:
        raise ValueError("too few points for safe-set hull")
    try:
        equations = ConvexHull(points).equations
    except QhullError as error:
        raise ValueError("safe-set points are degenerate; cannot construct a full hull") from error
    count = len(equations)
    padded = ((count + bucket - 1) // bucket) * bucket
    array = np.zeros((padded, equations.shape[1]), dtype=equations.dtype)
    array[:count] = equations
    # Build the mask on the host: JAX arange/comparison would compile separately
    # for each facet count while the car is running.
    mask = np.arange(padded) < count
    if dtype is not None:
        array = array.astype(np.dtype(dtype))
    return Hull(jax.device_put(array), jax.device_put(mask))


def build_safe_geometry(points, config, dtype=None):
    if config.safe_set_query == "implicit":
        from .implicit_hull import build_point_hull
        return build_point_hull(points, config.implicit_hull_point_bucket, dtype)
    if config.safe_set_query == "nf_density":
        raise ValueError("nf_density requires a fitted density snapshot, not a geometric hull")
    return build_hull(points, config.hull_bucket, dtype)


class PrecompiledHullEvaluator:
    """A bounded table of AOT hull scorers, following the original TWIT method."""

    def __init__(self, samples, candidates, bucket=10, limit=1200, dtype=jnp.float64):
        candidate_counts = (candidates,) if isinstance(candidates, int) else tuple(candidates)
        if not candidate_counts or min(samples, *candidate_counts, bucket) < 1 or limit <= bucket:
            raise ValueError("Hull precompile counts must be positive and limit must exceed bucket")
        self.batch_sizes = tuple(sorted({samples, *candidate_counts}))
        self.sizes = tuple(range(bucket, limit, bucket))
        self.bucket, self.dtype = bucket, np.dtype(dtype)
        self.compiled = {}
        self.compiled_many = {}
        self._compiled_batch_sizes = ()

    def precompile(self, emit=lambda *args, **kwargs: None):
        if self._compiled_batch_sizes == self.batch_sizes:
            return
        missing = [(count, size) for count in self.batch_sizes for size in self.sizes
                   if (count, size) not in self.compiled]
        if not missing:
            return
        started = time.perf_counter()
        emit(
            "hull_precompile_started",
            bucket=self.bucket,
            max_facets=self.sizes[-1],
            variants=len(missing),
            dtype=self.dtype.name,
        )
        queries = {count: jnp.zeros((count, 5), dtype=self.dtype) for count in self.batch_sizes}
        hulls = {
            size: Hull(jnp.zeros((size, 6), dtype=self.dtype), jnp.ones(size, dtype=bool))
            for size in self.sizes
        }
        # As in TWIT: lower the finite sizes, compile in parallel, retain executable
        # objects, then execute/wait once so startup includes GPU kernel loading.
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {}
            for count, size in missing:
                lowered = hull_distance.lower(queries[count], hulls[size])
                futures[count, size] = pool.submit(lowered.compile)
            compiled = {key: future.result() for key, future in futures.items()}
        for (count, size), executable in compiled.items():
            executable(queries[count], hulls[size]).block_until_ready()
        self.compiled.update(compiled)
        self._compiled_batch_sizes = self.batch_sizes
        emit(
            "hull_precompile_finished",
            variants=len(compiled),
            elapsed=time.perf_counter() - started,
        )

    def ensure_batch(self, count, emit=lambda *args, **kwargs: None):
        """Add an actually active proposal shape, retaining all existing executables."""
        if count not in self.batch_sizes:
            self.batch_sizes = tuple(sorted((*self.batch_sizes, count)))
        self.precompile(emit)

    def evaluate_many(self, states, hull):
        """Batch queries inside a bounded executable, retaining every facet."""
        if states.ndim != 2 or states.shape[1] != 5 or not len(states):
            raise ValueError("particle hull queries must have nonempty shape (N, 5)")
        if not len(hull.mask) or len(hull.mask) % self.bucket:
            raise ValueError("Build the hull using the configured precompile bucket")
        self.precompile_many((len(states),))
        result = None
        maximum = self.sizes[-1]
        equations, mask = np.asarray(hull.equations), np.asarray(hull.mask)
        for start in range(0, len(mask), maximum):
            end = min(start + maximum, len(mask))
            block = Hull(jax.device_put(equations[start:end]), jax.device_put(mask[start:end]))
            distance = self.compiled_many[len(states), end - start](states, block)
            result = distance if result is None else jnp.maximum(result, distance)
        return result

    def precompile_many(self, query_counts, emit=lambda *a, **k: None):
        """Transform before AOT compilation; never nest stored Compiled objects."""
        missing = [(count, size) for count in sorted(set(query_counts)) for size in self.sizes
                   if (count, size) not in self.compiled_many]
        if not missing:
            return
        started = time.perf_counter()
        emit("particle_hull_precompile_started", variants=len(missing))
        queries = {count: jnp.zeros((count, 5), dtype=self.dtype) for count in {n for n, _ in missing}}
        hulls = {size: Hull(jnp.zeros((size, 6), dtype=self.dtype), jnp.ones(size, bool))
                 for size in {s for _, s in missing}}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {}
            for count, size in missing:
                block_size = min(count, max(self.batch_sizes))
                lowered = blocked_hull_distance.lower(queries[count], hulls[size], block_size)
                futures[count, size] = pool.submit(lowered.compile)
            compiled = {key: future.result() for key, future in futures.items()}
        # Warm each executable before driving, including GPU module loading.
        for (count, size), executable in compiled.items():
            executable(queries[count], hulls[size]).block_until_ready()
        self.compiled_many.update(compiled)
        emit("particle_hull_precompile_finished", variants=len(compiled),
             seconds=time.perf_counter() - started)

    def evaluate(self, states, hull):
        if not self.compiled:
            raise RuntimeError("Precompile hull evaluators before control updates")
        if states.ndim != 2 or states.shape[1] != 5 or len(states) not in self.batch_sizes:
            raise ValueError("Hull query shape must match the sample or candidate batch")
        if hull.equations.shape != (len(hull.mask), 6) or not len(hull.mask):
            raise ValueError("Expected nonempty five-dimensional hull equations and mask")
        if len(hull.mask) % self.bucket:
            raise ValueError("Build the hull using the configured precompile bucket")
        maximum = self.sizes[-1]
        # The common case dispatches the exact precompiled size with no new JIT.
        if len(hull.mask) <= maximum:
            return self.compiled[len(states), len(hull.mask)](states, hull)
        # Oversized hulls reuse the same bounded executables; never drop facets or
        # add a new hull scorer to the table during driving.
        result = None
        equations, mask = np.asarray(hull.equations), np.asarray(hull.mask)
        for start in range(0, len(mask), maximum):
            end = min(start + maximum, len(mask))
            block = Hull(jax.device_put(equations[start:end]), jax.device_put(mask[start:end]))
            distance = self.compiled[len(states), end - start](states, block)
            result = distance if result is None else jnp.maximum(result, distance)
        return result


def within_footprint_limit(frenet, corners, limit):
    """Stored states whose body corners all stay within the track limit (same corner model as the planner)."""
    frenet = np.asarray(frenet)
    corners = np.asarray(corners, dtype=float)
    psi = frenet[:, 4:5]
    ey = frenet[:, 1:2] + corners[:, 0] * np.sin(psi) + corners[:, 1] * np.cos(psi)
    return np.abs(ey).max(axis=1) <= limit


class SafeSetEmpty(ValueError):
    pass


class SafeSet:
    def __init__(self, planner, timestep, track_length, seed=0, randomness=None):
        self.config = planner
        self.timestep = timestep
        self.track_length = track_length
        self.rng = np.random.default_rng(seed) if randomness is None else randomness.host
        self.previous = None
        self.previous_trajectory = None
        self.frenet, self.cartesian = [], []
        self.controls, self.control_masks = [], []
        self.state_ids = []
        self.tags = []
        self.previous_tag = None
        self.state_tags = []
        self.previous_state_tag = None
        self.condition = None
        self._array_cache = None
        self.change_monitor = None
        self.memory_tagger = None
        self.footprint = None
        self._stretch_speed = {}
        self._cap_cache = None
        self.record_info = []
        self.pending_info = None
        self.previous_info = None
        self.stored_value_table = None
        self.trained_baseline = None
        self.baselines = {}
        self.value_records = None
        self.last_change = None

    @staticmethod
    def _state_ids(trajectory, count):
        # A learning-lap row is the POST-state of this recorded control step.
        if trajectory is None:
            return np.full((count, 2), -1, dtype=np.int64)
        return np.column_stack((np.full(count, trajectory.attempt_id), trajectory.steps))

    def restore_state_ids(self, trajectories):
        """Recover provenance for checkpoint records from original successes.

        Old checkpoints/imported init arrays do not carry state identities. Only
        exact matches to reconstructed records acquire IDs; unknown imports stay
        ineligible for density calibration until replaced by fresh records.
        """
        replay = SafeSet(self.config, self.timestep, self.track_length)
        for trajectory in trajectories:
            replay.add_lap(trajectory.as_lap(), trajectory)
        self.state_ids = []
        cursor = 0
        for record, cartesian in zip(self.frenet, self.cartesian, strict=True):
            match = None
            # Repeated laps can have identical Frenet arrays. Consume matches
            # in chronological order so each record keeps its own measured IDs.
            for index in range(cursor, len(replay.frenet)):
                if (np.array_equal(record, replay.frenet[index])
                        and np.array_equal(cartesian, replay.cartesian[index])):
                    match, cursor = replay.state_ids[index], index + 1
                    break
            self.state_ids.append(
                np.full((len(record), 2), -1, dtype=np.int64) if match is None else match
            )

    def density_data(self):
        """The retained geometry's unique post-states and measured identities."""
        if not self.frenet or len(self.state_ids) != len(self.frenet):
            return None
        # -1 marks unknown provenance; imported warm-up attempts use a separate
        # negative namespace so they cannot collide with new positive attempts.
        if any(ids.shape != (len(record), 2) or np.any(ids[:, 0] == -1) or np.any(ids[:, 1] < 0)
               for record, ids in zip(self.frenet, self.state_ids, strict=True)):
            return None
        ids = np.concatenate(self.state_ids)
        # Prefixes appear both as an extension and in the next retained lap.
        # Deduplicate by identity, not coordinates; different laps can coincide.
        _, rows = np.unique(ids, axis=0, return_index=True)
        rows.sort()
        return self.arrays()[0][rows, :5], ids[rows]

    def _state_count(self, count):
        if not count:
            return 0
        records, identities = self.frenet[-count:], self.state_ids[-count:]
        if len(identities) == len(records) and all(
            ids.shape == (len(record), 2) and np.all(ids[:, 0] != -1) and np.all(ids[:, 1] >= 0)
            for record, ids in zip(records, identities, strict=True)
        ):
            return len(np.unique(np.concatenate(identities), axis=0))
        # Legacy/state-only init arrays lack measured identities. Cartesian
        # extension copies are exact duplicates even when Frenet progress is lifted.
        return len(np.unique(np.concatenate(self.cartesian[-count:])[:, :7], axis=0))

    @property
    def state_count(self):
        return self._state_count(len(self.frenet))

    def state_mode(self):
        return getattr(self.config, "condition_mode", "lap") == "state" and getattr(self.config, "condition_threshold", 0.0) > 0

    def active(self):
        """Records used for the hull: all of them, or with condition tags those closest to the current belief."""
        count = len(self.frenet)
        threshold = getattr(self.config, "condition_threshold", 0.0)
        if self.state_mode() or self.condition is None or threshold <= 0 or not any(tag is not None for tag in self.tags):
            return tuple(range(count))
        tags = self.tags + [None] * (count - len(self.tags))
        distances = np.array([np.inf if tag is None else float(np.linalg.norm(np.asarray(tag) - self.condition))
                              for tag in tags])
        chosen = np.flatnonzero(distances <= threshold)
        minimum = min(getattr(self.config, "condition_min_laps", self.config.safe_set_size), count)
        if len(chosen) < minimum:
            chosen = np.argsort(distances, kind="stable")[:minimum]
        return tuple(sorted(int(i) for i in chosen))

    def trim(self):
        """Keep the newest sufficient suffix, preserving the configured lap floor."""
        while len(self.tags) < len(self.frenet):
            self.tags.insert(0, None)
        while len(self.state_tags) < len(self.frenet):
            self.state_tags.insert(0, None)
        count = min(self.config.safe_set_size, len(self.frenet))
        minimum = self.config.safe_set_min_states
        if minimum:
            while count < len(self.frenet) and self._state_count(count) < minimum:
                count += 1
        while len(self.record_info) < len(self.frenet):
            self.record_info.insert(0, None)
        for field in ("frenet", "cartesian", "controls", "control_masks", "state_ids", "tags", "state_tags", "record_info"):
            values = getattr(self, field)
            setattr(self, field, values[-count:] if count else [])
        return count

    @property
    def signature(self):
        # Records are immutable; keep ownership in the cache to prevent id reuse.
        return tuple(id(row) for row in self.frenet), tuple(id(row) for row in self.cartesian), self.active()

    def arrays(self):
        signature = self.signature
        if self._array_cache is None or self._array_cache[0] != signature:
            active = signature[2]
            tags = self.state_tags + [None] * (len(self.frenet) - len(self.state_tags))
            self._array_cache = (signature, np.concatenate([self.frenet[i] for i in active]),
                                 np.concatenate([self.cartesian[i] for i in active]),
                                 tuple(self.frenet), tuple(self.cartesian),
                                 np.concatenate([np.full(len(self.frenet[i]), np.nan) if tags[i] is None else tags[i]
                                                 for i in active]),
                                 np.concatenate([np.full(len(self.frenet[i]), i) for i in active]))
        return self._array_cache[1:3]

    def state_tag_arrays(self):
        """Per-point grip tags and record index, aligned with arrays()."""
        self.arrays()
        return self._array_cache[5], self._array_cache[6]

    def condition_filter(self, indices, tags, records):
        """Keep whole records over this hull window, so the kept points still cover the window: each record's grip for
        the window is the median tag of its points there; keep records within condition_threshold of the newest
        record's value (what the last lap found on this stretch), or of the current estimate when that is lower by more
        than condition_threshold; at least condition_min_laps records."""
        known = indices[np.isfinite(tags[indices])]
        if not len(known):
            self.last_filter = {"laps": 0, "kept": 0, "fallback": False, "reference": np.nan}
            return indices
        ids = np.unique(records[known])
        values = np.array([np.median(tags[known[records[known] == i]]) for i in ids])
        expected = float(values[ids == ids.max()][0])
        threshold = self.config.condition_threshold
        higher_is_worse = getattr(self.config, "condition_tag", "readout") == "bicycle_error"
        current = self.condition[0] if self.condition is not None and np.isfinite(self.condition[0]) else None
        if current is not None and (current > expected + threshold if higher_is_worse else current < expected - threshold):
            expected = float(current)
        distance = np.abs(values - expected)
        chosen = ids[distance <= threshold]
        minimum = min(getattr(self.config, "condition_min_laps", 4), len(ids))
        fallback = len(chosen) < minimum
        if fallback:
            if getattr(self.config, "condition_fallback", "closest") == "newest":
                chosen = ids[-minimum:]
            else:
                chosen = ids[np.argsort(distance, kind="stable")[:minimum]]
        self.last_filter = {"laps": int(len(ids)), "kept": int(len(chosen)), "fallback": bool(fallback),
                            "reference": float(expected)}
        return indices[np.isin(records[indices], chosen)]

    def change_records(self, mode):
        """Record indices for a change-monitor mode: conservative = the slowest laps from before the change (warm-up
        laps first); new = laps driven fully after the change (conservative if too few); normal = every record."""
        from sit_lmpc.planners.change_monitor import CONSERVATIVE, NEW
        monitor = self.change_monitor
        info = self.record_info + [None] * (len(self.frenet) - len(self.record_info))
        known = [(i, r) for i, r in enumerate(info) if r is not None]
        if mode == NEW:
            new = [i for i, r in known if r["lap"] > monitor.detection_lap]
            if len(new) >= monitor.new_laps:
                return new, NEW
            mode = CONSERVATIVE
        if mode == CONSERVATIVE:
            old = [(i, r) for i, r in known if r["lap"] < monitor.detection_lap]
            old.sort(key=lambda item: (not item[1]["warmup"], -item[1]["laptime"]))
            chosen = [i for i, _ in old[:getattr(self.config, "change_conservative_laps", 2)]]
            if chosen:
                return chosen, CONSERVATIVE
        return list(range(len(self.frenet))), 0

    def tag_records(self, lo, hi):
        """Condition-aware records for a hull window after a detected change: laps whose stored per-stretch tag
        matches each stretch's current condition (changed vs normal, judged against the limit at detection). A
        stretch not yet judged, or a changed stretch with fewer than new_laps matching laps, falls back to the
        slowest pre-change laps."""
        from sit_lmpc.planners.change_monitor import CONSERVATIVE
        monitor = self.change_monitor
        span = np.arange(np.floor(lo / monitor.stretch), np.floor(hi / monitor.stretch) + 1).astype(int) % monitor.count
        info = self.record_info + [None] * (len(self.frenet) - len(self.record_info))
        if np.any((monitor.mode[span] == CONSERVATIVE) & ~monitor.changed[span]):
            chosen, used = self.change_records(CONSERVATIVE)
            return chosen, used
        match = []
        for i, r in enumerate(info):
            if r is None or r.get("tags") is None:
                continue
            tags = np.asarray(r["tags"])
            ok = True
            for k in span:
                if not np.isfinite(tags[k]):
                    continue
                if bool(tags[k] > monitor.pre_limit[k]) != bool(monitor.changed[k]):
                    ok = False
                    break
            if ok:
                match.append(i)
        if monitor.changed[span].any() and len(match) < monitor.new_laps:
            return self.change_records(CONSERVATIVE)
        if not match:
            return list(range(len(self.frenet))), 0
        return match, 2 if monitor.changed[span].any() else 3

    def change_filter(self, indices, records, lo, hi):
        mode = self.change_monitor.window_mode(lo, hi)
        tag_mode = getattr(self.config, "change_safe_set", "laps") == "tag"
        if mode == 0 and not tag_mode:
            self.last_change = {"mode": 0, "records": -1}
            return indices
        chosen, used = self.tag_records(lo, hi) if tag_mode else self.change_records(mode)
        if used == 0:
            self.last_change = {"mode": 0, "records": -1}
            return indices
        kept = indices[np.isin(records[indices], chosen)]
        if len(kept) < 6:
            self.last_change = {"mode": 0, "records": -1, "too_few_points": True}
            return indices
        self.last_change = {"mode": int(used), "records": len(chosen)}
        if getattr(self.config, "change_value", True) and used != 0:
            self.value_records = [(np.asarray(self.frenet[i][:, 0]), np.asarray(self.frenet[i][:, -1])) for i in chosen]
        return kept

    def stored_value(self, points=2048):
        """Best remaining time of any stored lap at each position, as one record of fixed length on an even grid."""
        if self.stored_value_table is None or self.stored_value_table[0] != len(self.frenet):
            end = max(float(record[:, 0].max()) for record in self.frenet)
            grid = np.linspace(0.0, end, points)
            best = np.full(points, -np.inf)
            for record in self.frenet:
                s = np.maximum.accumulate(record[:, 0])
                inside = (grid >= s[0]) & (grid <= s[-1])
                best[inside] = np.maximum(best[inside], np.interp(grid[inside], s, record[:, -1]))
            known = np.isfinite(best)
            best = np.maximum.accumulate(np.interp(grid, grid[known], best[known]))
            self.stored_value_table = (len(self.frenet), [(grid, best)])
        return self.stored_value_table[1]

    def value_baseline(self, generation):
        """The stored-laps value that the network of this training round was trained against (after a resume: today's)."""
        if self.baselines.get(generation) is None:
            self.baselines[generation] = self.stored_value()[0]
        return self.baselines[generation]

    def window(self, bounds, speed):
        return (bounds[0] - speed * (self.config.reference_interval - 1) * self.timestep,
                bounds[1] + speed * (self.config.reference_interval + 1) * self.timestep)

    def select_bounds(self, bounds, speed):
        return self.select_window(*self.window(bounds, speed))

    def select_window(self, lo, hi, rng=None):
        rng = self.rng if rng is None else rng
        arr_f, arr_c = self.arrays()
        tags, records = self.state_tag_arrays()
        if len(arr_f) > self.config.safe_set_max_points:
            inds = rng.choice(len(arr_f), self.config.safe_set_max_points, replace=False)
            arr_f, arr_c, tags, records = arr_f[inds], arr_c[inds], tags[inds], records[inds]
        indices = np.flatnonzero((arr_f[:, 0] > lo) & (arr_f[:, 0] < hi))
        keep = self.cap_mask()
        if keep is not None:
            indices = indices[keep[records[indices], self.stretch_index(arr_f[indices, 0])]]
        if self.footprint is not None:
            indices = indices[within_footprint_limit(arr_f[indices], *self.footprint)]
        if self.memory_tagger is not None:
            tag_keep = self.memory_tagger.mask(self.frenet, self.stretch_index)
            kept = indices[tag_keep[records[indices], self.stretch_index(arr_f[indices, 0])]]
            if len(kept) >= 6:
                indices = kept
        self.value_records = self.stored_value() if self.config.value_source == "stored_laps" else None
        if self.change_monitor is not None and self.change_monitor.active:
            indices = self.change_filter(indices, records, lo, hi)
        if self.state_mode():
            indices = self.condition_filter(indices, tags, records)
            self.last_filter = dict(getattr(self, "last_filter", {}), points=int(len(indices)))
        if len(indices) > self.config.hull_selection_points:
            indices = rng.choice(indices, self.config.hull_selection_points, replace=False)
        if len(indices) < 6:
            raise SafeSetEmpty("not enough local safe-set points for learned control")
        selected_f, selected_c = arr_f[indices], arr_c[indices]
        if (self.change_monitor is not None and self.change_monitor.active
                and getattr(self.config, "change_scale_safe_set", True)):
            factors = self.speed_scale(selected_f[:, 0], records[indices])
            if np.any(factors != 1.0):
                selected_f, selected_c = selected_f.copy(), selected_c.copy()
                selected_f[:, 3] *= factors
                selected_c[:, 3] *= factors
        return selected_f, selected_c

    def speed_scale(self, s, records):
        """Speed factor per selected state: the stretch's factor (ChangeMonitor.safe_set_factors) for states from
        laps driven before the detection, 1 for laps driven after it."""
        monitor = self.change_monitor
        info = self.record_info + [None] * (len(self.frenet) - len(self.record_info))
        pre = np.asarray([info[int(r)] is None or info[int(r)]["lap"] < monitor.detection_lap for r in records])
        idx = (np.floor(np.asarray(s) / monitor.stretch).astype(int)) % monitor.count
        return np.where(pre, monitor.safe_set_factors()[idx], 1.0)

    def speculate(self, window, dtype):
        """Do not consume the real host stream unless this geometry is accepted."""
        rng = deepcopy(self.rng)
        selected, reference = self.select_window(*window, rng=rng)
        hull = build_safe_geometry(selected[:, :5], self.config, dtype=dtype)
        return selected, reference, hull, deepcopy(rng.bit_generator.state), self.signature

    def add_lap(self, lap, trajectory=None, tag=None):
        # Summaries/dynamics retain measured wrapped states; only this learning
        # view lifts the finish-crossing endpoint to L+s. Offline lap-only input
        # has no collector progress, so unwrap its consecutive post-step states.
        lap = (
            trajectory.as_learning_lap(self.track_length)
            if trajectory is not None
            else lap.with_unwrapped_progress(self.track_length)
        )
        new = False
        if self.previous is not None:
            previous = self.previous
            extend_s = (
                np.max(lap.frenet[:, 3])
                * self.config.extension_seconds
                * self.config.horizon
                * self.timestep
            )
            # Extension is a contiguous STARTING prefix, never a later return
            # to small s or the terminal finish crossing (even for large limits).
            prefix = lap.frenet[:, 0] < min(extend_s, self.track_length)
            indices = np.flatnonzero(np.logical_and.accumulate(prefix))
            old_f = np.column_stack([previous.frenet, previous.times])
            next_f = np.column_stack([lap.frenet[indices], lap.times[indices]])
            next_f[:, 0] += self.track_length
            combined_f = np.concatenate([old_f, next_f])
            combined_f[: len(old_f), -1] -= combined_f[:, -1].max()
            combined_c = np.concatenate([previous.cartesian, lap.cartesian[indices]])
            combined_c = np.column_stack([combined_c, combined_f[:, -1]])
            combined_f.setflags(write=False)
            combined_c.setflags(write=False)
            while len(self.tags) < len(self.frenet):
                self.tags.insert(0, None)
            while len(self.state_tags) < len(self.frenet):
                self.state_tags.insert(0, None)
            while len(self.record_info) < len(self.frenet):
                self.record_info.insert(0, None)
            self.frenet.append(combined_f)
            self.cartesian.append(combined_c)
            self.record_info.append(self.previous_info)
            self.tags.append(self.previous_tag)
            current_state_tag = self._state_tag(tag, len(lap.frenet))
            if self.previous_state_tag is None or current_state_tag is None:
                self.state_tags.append(None)
            else:
                self.state_tags.append(np.concatenate([self.previous_state_tag, current_state_tag[indices]]))
            ids = np.concatenate((
                self._state_ids(self.previous_trajectory, len(previous.times)),
                self._state_ids(trajectory, len(lap.times))[indices],
            ))
            ids.setflags(write=False)
            while len(self.state_ids) < len(self.frenet) - 1:
                self.state_ids.append(np.full(
                    (len(self.frenet[len(self.state_ids)]), 2), -1, dtype=np.int64
                ))
            self.state_ids.append(ids)
            old_u = np.zeros((len(previous.times), 2))
            old_mask = np.zeros(len(previous.times), dtype=bool)
            if self.previous_trajectory is not None:
                old_u[:-1] = self.previous_trajectory.controls[1:]
                old_mask[:-1] = True
                if trajectory is not None and len(indices) and indices[0] == 0 and np.array_equal(
                    previous.cartesian[-1], trajectory.cartesian[0]
                ):
                    old_u[-1] = trajectory.controls[0]
                    old_mask[-1] = True
            next_u = np.zeros((len(indices), 2))
            next_mask = np.zeros(len(indices), dtype=bool)
            if trajectory is not None:
                next_mask = indices + 1 < len(trajectory.controls)
                next_mask[:-1] &= np.diff(indices) == 1
                next_u[next_mask] = trajectory.controls[indices[next_mask] + 1]
            controls = np.concatenate((old_u, next_u))
            mask = np.concatenate((old_mask, next_mask))
            controls.setflags(write=False)
            mask.setflags(write=False)
            # State-only quick-load records can lack action arrays. Keep explicit
            # invalid placeholders rather than assigning fictional next actions.
            while len(self.controls) < len(self.frenet) - 1:
                record = self.frenet[len(self.controls)]
                self.controls.append(np.zeros((len(record), 2)))
                self.control_masks.append(np.zeros(len(record), dtype=bool))
            self.controls.append(controls)
            self.control_masks.append(mask)
            self.trim()
            new = True
        self.previous = lap
        self.previous_trajectory = trajectory
        self.previous_info = self.pending_info
        self.pending_info = None
        self.previous_tag = None if tag is None or np.ndim(tag) and len(np.ravel(tag)) > 1 else np.asarray(tag, dtype=float)
        self.previous_state_tag = self._state_tag(tag, len(lap.frenet))
        return new

    @staticmethod
    def _state_tag(tag, count):
        """A per-point tag array (any length) resampled to the lap's rows, or None for lap-level or missing tags."""
        if tag is None:
            return None
        values = np.ravel(np.asarray(tag, dtype=float))
        if len(values) < 2:
            return None
        if len(values) == count:
            return values
        return np.interp(np.linspace(0, len(values) - 1, count), np.arange(len(values)), values)

    @property
    def ready(self):
        return len(self.frenet) >= self.config.safe_set_size

    def stretch_geometry(self):
        from sit_lmpc.planners.change_monitor import stretch_length
        stretch = stretch_length(self.config, self.track_length)
        count = max(1, int(np.ceil(float(self.track_length) / stretch)))
        return float(self.track_length) / count, count

    def stretch_index(self, s):
        length, count = self.stretch_geometry()
        return (np.floor((np.asarray(s) % float(self.track_length)) / length).astype(int)) % count

    def cap_mask(self):
        """Safe-set cap (safe_set_cap_laps = K > 0): per stretch, keep the newest K stored laps plus the ones with
        the highest and the lowest mean speed on that stretch (the fastest keeps what the car has learned, the slowest
        a slow fallback); after a detected change also every lap driven after it and the slowest pre-change laps the
        conservative fallback uses. Returns a (records, stretches) mask, or None without a cap."""
        cap = int(getattr(self.config, "safe_set_cap_laps", 0) or 0)
        if cap <= 0 or not self.frenet:
            return None
        monitor = self.change_monitor
        key = (tuple(id(row) for row in self.frenet), cap,
               None if monitor is None else (monitor.active, monitor.detection_lap))
        if self._cap_cache is not None and self._cap_cache[0] == key:
            return self._cap_cache[1]
        _, count = self.stretch_geometry()
        n = len(self.frenet)
        speeds = np.full((n, count), np.inf)
        for r, record in enumerate(self.frenet):
            cached = self._stretch_speed.get(id(record))
            if cached is None or cached[0] is not record:
                k = self.stretch_index(record[:, 0])
                total = np.bincount(k, weights=record[:, 3], minlength=count)
                steps = np.bincount(k, minlength=count)
                cached = (record, np.where(steps > 0, total / np.maximum(steps, 1), np.inf))
                self._stretch_speed[id(record)] = cached
            speeds[r] = cached[1]
        keep = np.zeros((n, count), bool)
        keep[max(0, n - cap):, :] = True
        finite = np.isfinite(speeds).any(axis=0)
        slowest = np.argmin(speeds, axis=0)
        keep[slowest[finite], np.flatnonzero(finite)] = True
        fastest = np.argmax(np.where(np.isfinite(speeds), speeds, -np.inf), axis=0)
        keep[fastest[finite], np.flatnonzero(finite)] = True
        if monitor is not None and monitor.active:
            from sit_lmpc.planners.change_monitor import CONSERVATIVE
            info = self.record_info + [None] * (n - len(self.record_info))
            after = [i for i, r in enumerate(info) if r is not None and r["lap"] > monitor.detection_lap]
            fallback, _ = self.change_records(CONSERVATIVE)
            keep[sorted(set(after) | set(fallback)), :] = True
        self._cap_cache = (key, keep)
        return keep

    def capped_rows(self, r, record):
        keep = self.cap_mask()
        if keep is None:
            return np.ones(len(record), bool)
        return keep[r, self.stretch_index(record[:, 0])]

    def training_data(self, input_mode="state"):
        if not self.frenet:
            raise ValueError("safe set has no completed pairs of laps")
        if input_mode == "state_tag":
            monitor = self.change_monitor
            info = self.record_info + [None] * (len(self.frenet) - len(self.record_info))
            rows = []
            for i, (record, r) in enumerate(zip(self.frenet, info)):
                if r is None or r.get("tags") is None:
                    continue
                tags = np.nan_to_num(np.asarray(r["tags"], float), nan=0.0)
                idx = (np.floor(record[:, 0] / monitor.stretch).astype(int)) % monitor.count
                keep = self.capped_rows(i, record)
                rows.append(np.column_stack([record[:, :5], tags[idx], record[:, -1]])[keep])
            return np.concatenate(rows)
        if input_mode == "state_action":
            if len(self.controls) != len(self.frenet):
                raise ValueError(
                    "state-action value training needs aligned controls; collect fresh warm-up laps"
                )
            rows = [
                np.column_stack((record[mask, :5], control[mask], record[mask, -1]))[self.capped_rows(i, record)[mask]]
                for i, (record, control, mask) in enumerate(zip(
                    self.frenet, self.controls, self.control_masks, strict=True
                ))
            ]
            data = np.concatenate(rows)
            if not len(data):
                raise ValueError("state-action value training has no known next actions")
            return data
        if input_mode != "state":
            raise ValueError("input_mode must be state or state_action")
        data = np.concatenate(
            [np.column_stack([record[:, :5], record[:, -1]])[self.capped_rows(i, record)]
             for i, record in enumerate(self.frenet)]
        )
        if self.config.value_source == "stored_laps_plus_network":
            self.trained_baseline = self.stored_value()[0]
            data[:, -1] -= np.interp(data[:, 0], *self.trained_baseline)
        return data

    def select(self, terminals, speed):
        return self.select_bounds((np.min(terminals[:, 0]), np.max(terminals[:, 0])), speed)
