import threading
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from sit_lmpc.dynamics.ensemble import rollout_prediction


class AsyncPlanner:
    def __init__(self, learned, to_frenet, emit=lambda *args, **kwargs: None, lead=1, max_lead=5):
        self.learned = learned
        self.to_frenet = to_frenet
        self.emit = emit
        self.lead = lead
        self.max_lead = max_lead
        self.thread = None
        self.error = None
        self.latest = None
        self.current = None
        self.seen = None
        self.submitted = None
        self.arrivals = []
        self.stale_steps = 0

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError("asynchronous planner update failed") from error

    def reset(self):
        self.wait()
        self.latest = None
        self.current = None
        self.seen = None
        self.submitted = None

    def _actions_from(self, plan_entry, step, count):
        _, base, plan = plan_entry
        rows = []
        for k in range(count):
            offset = step + k - base
            rows.append(plan[offset] if 0 <= offset < len(plan) else np.zeros(plan.shape[1], plan.dtype))
        return np.asarray(rows)

    def _work(self, index, base, model, state, frenet, current, args, kwargs):
        try:
            self.learned.model = model
            if current is not None and base > index:
                ahead = self._actions_from(current, index, base - index)
                predicted = np.asarray(rollout_prediction(model, jnp.asarray(state, jnp.float32),
                                                          jnp.asarray(ahead, jnp.float32))[0])[-1]
                state = np.asarray(predicted, dtype=np.asarray(state).dtype)
                frenet = self.to_frenet(state)
            if current is not None:
                _, plan_base, plan = current
                rest = plan[max(base - plan_base - 1, 0):]
                pad = np.zeros((len(plan) - len(rest), plan.shape[1]), plan.dtype)
                self.learned.actions = jnp.asarray(np.concatenate([rest, pad]), self.learned.actions.dtype)
            result = self.learned.update(state, frenet, *args, **kwargs)
            self.latest = (result, base, np.asarray(self.learned.actions))
        except Exception as error:
            self.error = error

    def step(self, index, model, state, frenet, *args, **kwargs):
        if self.error is not None:
            self.wait()
        if self.latest is not None and self.latest is not self.seen:
            self.seen = self.latest
            if self.submitted is not None:
                self.arrivals = (self.arrivals + [index - self.submitted])[-5:]
                self.lead = int(min(max(max(self.arrivals), 1), self.max_lead))
        if self.latest is not None and self.latest is not self.current and self.latest[1] <= index:
            self.current = self.latest
        if not self.busy() and (self.latest is None or self.latest is self.current):
            self.wait()
            first = self.current is None
            base = index if first else index + self.lead
            self.submitted = index
            self.thread = threading.Thread(
                target=self._work, args=(index, base, model, np.asarray(state), np.asarray(frenet), self.current,
                                         args, kwargs), name="async-planner", daemon=True)
            self.thread.start()
            if first:
                self.wait()
                self.current = self.seen = self.latest
        result, base, plan = self.current
        offset = index - base
        if offset < len(plan):
            self.stale_steps = 0
            action = plan[max(offset, 0)]
        else:
            self.stale_steps += 1
            if self.stale_steps == 1:
                self.emit("async_planner_stale", step=index, plan_step=base, horizon=len(plan))
            action = np.array([0.0, -1.0], plan.dtype)
        return replace(result, action=np.asarray(action)), offset
