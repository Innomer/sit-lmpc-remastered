import numpy as np


class MemoryTagger:
    def __init__(self, track_length, stretch, count, threshold=1.0, lag_steps=10, reference_laps=3,
                 crash_factor=0.95, place_window=0.5, speed_window=0.4):
        self.track_length = float(track_length)
        self.stretch = float(stretch)
        self.count = int(count)
        self.threshold = float(threshold)
        self.lag_steps = int(lag_steps)
        self.reference_laps = int(reference_laps)
        self.crash_factor = float(crash_factor)
        self.place_window = float(place_window)
        self.speed_window = float(speed_window)
        self.reference_s = []
        self.reference_states = []
        self.reference_memory = []
        self.changed = np.zeros(self.count, bool)
        self.crash_caps = np.full(self.count, np.inf)
        self.caps = np.full(self.count, np.inf)
        self.records = {}
        self.pending = None
        self.previous = None
        self.history = []
        self.version = 0
        self.cached = None
        self.device_caps = None

    @staticmethod
    def demand(rows):
        rows = np.asarray(rows, float)
        if len(rows) == 0:
            return np.nan
        return float(np.percentile(np.abs(rows[:, 3] * rows[:, 5]), 90))

    def index(self, s):
        return (np.floor((np.asarray(s) % self.track_length) / self.stretch).astype(int)) % self.count

    def ready(self):
        return len(self.reference_s) >= self.reference_laps

    def lagged(self, s, states, memory):
        n = min(len(s), len(states), len(memory)) - self.lag_steps
        if n <= 0:
            return None
        return (np.asarray(s[:n], float) % self.track_length, np.asarray(states[:n], float),
                np.asarray(memory[self.lag_steps:self.lag_steps + n], float))

    def stretch_tags(self, s, states, memory):
        rs = np.concatenate(self.reference_s)
        rx = np.concatenate(self.reference_states)
        rh = np.concatenate(self.reference_memory)
        distance = np.full(len(s), np.nan)
        for i in range(len(s)):
            gap = np.abs(rs - s[i])
            gap = np.minimum(gap, self.track_length - gap)
            near = np.flatnonzero((gap < self.place_window) & (np.abs(rx[:, 3] - states[i, 3]) < self.speed_window))
            if len(near) == 0:
                continue
            score = (np.abs(rx[near, 3] - states[i, 3]) / self.speed_window
                     + np.abs(rx[near, 5] - states[i, 5]) / 0.5 + np.abs(rx[near, 6] - states[i, 6]) / 0.05)
            j = near[np.argmin(score)]
            distance[i] = np.linalg.norm(memory[i] - rh[j])
        tags = np.full(self.count, np.nan)
        idx = self.index(s)
        for k in range(self.count):
            m = (idx == k) & np.isfinite(distance)
            if m.sum() >= 3:
                tags[k] = float(np.median(distance[m]))
        return tags

    def finish_attempt(self, s, states, memory, success, learned, crashed=None):
        self.pending = None
        if not learned:
            return None
        if not self.ready():
            if success:
                lagged = self.lagged(s, states, memory)
                if lagged is not None:
                    self.reference_s.append(lagged[0])
                    self.reference_states.append(lagged[1])
                    self.reference_memory.append(lagged[2])
            return None
        tags = np.full(self.count, np.nan)
        lagged = self.lagged(s, states, memory)
        if lagged is not None:
            tags = self.stretch_tags(*lagged)
        known = np.isfinite(tags)
        flagged = known & (tags > self.threshold)
        self.changed[known] = flagged[known]
        crash = None
        if not success and (crashed is None or crashed):
            k = int(self.index(s[-1]))
            rows = np.asarray(states)[:-5]
            where = self.index(np.asarray(s)[:-5])
            asked = []
            for j in (k, (k - 1) % self.count):
                self.changed[j] = True
                current = self.caps[j] if np.isfinite(self.caps[j]) else self.demand(rows[where == j])
                if np.isfinite(current):
                    self.crash_caps[j] = min(self.crash_caps[j], self.crash_factor * current)
                asked.append(current)
            crash = (k, asked[0])
        self.version += 1
        if success:
            self.pending = flagged
        self.history.append({"tags": [None if not np.isfinite(t) else round(float(t), 3) for t in tags],
                             "changed": self.changed.astype(int).tolist(), "success": bool(success),
                             "crash": crash,
                             "limits": [None if not np.isfinite(c) else round(float(c), 2) for c in self.crash_caps]})
        return tags

    def assign(self, record):
        self.version += 1
        if record is not None and self.previous is not None:
            self.records[id(record)] = (record, self.previous)
        self.previous = self.pending if self.pending is not None else np.zeros(self.count, bool)
        self.pending = None

    def record_changed(self, record):
        item = self.records.get(id(record))
        if item is None or item[0] is not record:
            return np.zeros(self.count, bool)
        return item[1]

    def mask(self, frenet, stretch_index):
        key = (self.version, tuple(id(record) for record in frenet))
        if self.cached is not None and self.cached[0] == key:
            return self.cached[1]
        keep = self.build_mask(frenet, stretch_index)
        self.cached = (key, keep)
        return keep

    def build_mask(self, frenet, stretch_index):
        n = len(frenet)
        keep = np.ones((n, self.count), bool)
        caps = self.crash_caps.copy()
        if n == 0 or not self.changed.any():
            self.set_caps(caps)
            return keep
        tagged = np.stack([self.record_changed(record) for record in frenet])
        keep = tagged == self.changed[None, :]
        empty = ~keep.any(axis=0)
        keep[:, empty] = True
        for k in np.flatnonzero(self.changed):
            best = -np.inf
            for r in np.flatnonzero(keep[:, k] & tagged[:, k]):
                inside = stretch_index(frenet[r][:, 0]) == k
                if inside.any():
                    best = max(best, self.demand(frenet[r][inside]))
            caps[k] = min(best, self.crash_caps[k]) if np.isfinite(best) else self.crash_caps[k]
        self.set_caps(caps)
        return keep

    def set_caps(self, caps):
        if not np.array_equal(caps, self.caps):
            self.device_caps = None
        self.caps = caps
