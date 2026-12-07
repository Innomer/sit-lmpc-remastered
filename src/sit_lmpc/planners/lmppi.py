"""Learning MPPI: fixed analytical ST dynamics and a learned terminal value."""

from functools import partial
import time
import jax
import jax.numpy as jnp
import numpy as np
from sit_lmpc.dynamics.ensemble import (
    STEnsemble, predictor_rollout as rollout, rollout_prediction,
)
from sit_lmpc.training.value import predict_value
from sit_lmpc.training.risk import predict_risk, RiskSnapshot
from sit_lmpc.training.features import inference_snapshot
from .common import PlannerResult, returns, unit_range, weights, to_frenet
from .safe_set import build_safe_geometry, hull_distance, Hull, PrecompiledHullEvaluator
from .implicit_hull import ImplicitHullEvaluator
from sit_lmpc.training.safe_set_density import (
    DensitySnapshot, density_penalty, density_scores, density_violation, relaxation_cutoff,
    sample_normalized_density, density_method_metadata,
)
from .probabilistic import (
    SafetyStop, chance_probabilities, distribution_availability, lambda_table,
    select_constrained_candidate, configured_candidate_counts,
)


@jax.jit
def terminal_summary(states):
    valid = jnp.all(jnp.isfinite(states), axis=(1, 2))
    return (jnp.min(jnp.where(valid, states[:, -1, 0], jnp.inf)),
            jnp.max(jnp.where(valid, states[:, -1, 0], -jnp.inf)), jnp.any(valid))


@partial(jax.jit, static_argnames=("config",))
def sample_actions(previous, key, config):
    if previous.shape not in ((config.horizon, 2), (config.horizon + 1, 2)):
        raise ValueError("action sequence must contain H or H+1 controls")
    std = jnp.asarray(config.sample_std, dtype=previous.dtype)
    prefix = previous[: config.horizon]
    da = (
        jax.random.truncated_normal(
            key,
            (-1 - prefix) / std,
            (1 - prefix) / std,
            shape=(config.samples, config.horizon, 2),
        )
        * std
    )
    if len(previous) == config.horizon + 1:
        # Keep the original in-horizon draws identical for a given seed.
        tail = (
            jax.random.truncated_normal(
                jax.random.fold_in(key, 1),
                (-1 - previous[-1:]) / std,
                (1 - previous[-1:]) / std,
                shape=(config.samples, 1, 2),
            )
            * std
        )
        da = jnp.concatenate((da, tail), axis=1)
    da = da.at[0].set(0.0)
    actions = jnp.clip(previous[None] + da, -1, 1)
    return da, actions


@partial(jax.jit, static_argnames=("config",))
def sample_rollouts(model, state, previous, key, config):
    da, actions = sample_actions(previous, key, config)
    states = jax.vmap(lambda a: rollout(model, state, a, config.scan_rollout))(
        actions[:, : config.horizon]
    )
    return states, da, actions


@partial(jax.jit, static_argnames=("config",))
def sample_predictions(model, state, previous, key, config):
    """Share independent member paths with probability evaluators when possible."""
    da, actions = sample_actions(previous, key, config)
    prediction, members = candidate_predictions(model, state, actions, config)
    return prediction, members, da, actions


def sample_validity(previous, da, states, values, hull_distances):
    return (jnp.all(jnp.isfinite(states), axis=(1, 2))
            & jnp.all(jnp.isfinite(values.reshape(len(states), -1)), axis=1)
            & jnp.isfinite(hull_distances)
            & jnp.all(jnp.isfinite(da), axis=(1, 2))
            & jnp.all(jnp.isfinite(previous)))


SOFT_TERMS = ("risk",)
HARD_TIER = 1e7


def boundary_margins(config):
    """Per-step track-limit margin (horizon,): planner.boundary_margin as one value ramped linearly over the
    horizon (value / H at step 1 up to value at step H), or one value per step."""
    margin = config.boundary_margin
    if margin is None:
        return None
    if isinstance(margin, (int, float)):
        return np.linspace(margin / config.horizon, margin, config.horizon)
    return np.asarray(margin, dtype=float)


def reduced_speed_plans(previous, speed, factors, timestep, accel_scale, length):
    """Last step's plan (shifted) with its speed profile scaled by each factor: same steering, acceleration
    recomputed step by step to follow factor x the plan's own speed profile, within the acceleration limits."""
    plan = np.asarray(previous, dtype=float)[:length]
    nominal = float(speed) + np.cumsum(plan[:, 1] * accel_scale * timestep)
    out = []
    for factor in factors:
        current, accel = float(speed), []
        for k in range(length):
            target = max(0.0, factor * nominal[k])
            a = float(np.clip((target - current) / timestep, -accel_scale, accel_scale))
            current = max(0.0, current + a * timestep)
            accel.append(a / accel_scale)
        out.append(np.column_stack([plan[:, 0], accel]))
    return np.asarray(out)


@partial(jax.jit, static_argnames=("factors",))
def reduced_speed_plans_device(previous, speed, factors, timestep, accel_scale):
    """reduced_speed_plans on the device (no host round trip): same steering, acceleration recomputed step by step
    to follow factor x the plan's own speed profile within the acceleration limits."""
    nominal = speed + jnp.cumsum(previous[:, 1] * accel_scale * timestep)

    def one(factor):
        def step(current, target_speed):
            target = jnp.maximum(0.0, factor * target_speed)
            a = jnp.clip((target - current) / timestep, -accel_scale, accel_scale)
            return jnp.maximum(0.0, current + a * timestep), a / accel_scale
        _, accel = jax.lax.scan(step, speed, nominal)
        return jnp.stack([previous[:, 0], accel], axis=-1)

    return jnp.stack([one(factor) for factor in factors])


def with_previous_plan(candidates, previous):
    """Last step's plan, shifted by one step (zero-padded), as the last final-pick candidate."""
    return candidates.at[-1].set(jnp.asarray(previous, candidates.dtype)[: candidates.shape[1]])


def footprint_corners(length, width, offset):
    """The car body's four corners (4, 2) in the car frame about the state's reference point (centre of gravity)."""
    half_l, half_w = 0.5 * length, 0.5 * width
    return np.array([[offset + half_l, half_w], [offset + half_l, -half_w],
                     [offset - half_l, half_w], [offset - half_l, -half_w]])


def with_footprint(frenet, corners):
    """Frenet states whose e_y is the body corner furthest from the centre line (signed): corner (dx, dy) sits at
    e_y + dx sin(heading error) + dy cos(heading error), track curvature over half a car length ignored."""
    if corners is None:
        return frenet
    c = jnp.asarray(corners, frenet.dtype)
    psi = frenet[..., 4:5]
    ey = frenet[..., 1:2] + c[:, 0] * jnp.sin(psi) + c[:, 1] * jnp.cos(psi)
    worst = jnp.take_along_axis(ey, jnp.argmax(jnp.abs(ey), axis=-1, keepdims=True), axis=-1)[..., 0]
    return frenet.at[..., 1].set(worst)


def with_margin(frenet, margins):
    """Frenet states with |e_y| widened by the per-step margin, for the track-limit checks only."""
    if margins is None:
        return frenet
    widen = jnp.asarray(margins[: frenet.shape[-2]], frenet.dtype)
    return frenet.at[..., 1].add(jnp.sign(frenet[..., 1]) * widen)


def with_walls(frenet, corners, walls):
    """Frenet states whose e_y is the body corner that comes closest to breaking its side's limit, widened by how much
    nearer than the track-wide limit the real wall is at that position (walls: length, extra left, extra right)."""
    length, left, right = walls
    c = jnp.zeros((1, 2), frenet.dtype) if corners is None else jnp.asarray(corners, frenet.dtype)
    psi = frenet[..., 4:5]
    ey = frenet[..., 1:2] + c[:, 0] * jnp.sin(psi) + c[:, 1] * jnp.cos(psi)
    count = left.shape[0]
    cell = jnp.where(jnp.isfinite(frenet[..., 0]), jnp.mod(frenet[..., 0], length) / length * count, 0.0)
    cell = jnp.clip(cell.astype(jnp.int32), 0, count - 1)
    high = ey.max(axis=-1) + left[cell]
    low = ey.min(axis=-1) - right[cell]
    return frenet.at[..., 1].set(jnp.where(high >= -low, high, low))


@jax.jit
def speed_over_limit(frenet, limit):
    return jnp.clip((frenet[..., 3] - limit) / 0.5, 0.0, 1.0)


@partial(jax.jit, static_argnames=("length", "stretch", "count"))
def turn_over_limit(frenet, caps, length, stretch, count):
    idx = jnp.floor(jnp.mod(frenet[..., 0], length) / stretch).astype(jnp.int32) % count
    return jnp.clip((jnp.abs(frenet[..., 3] * frenet[..., 5]) - caps[idx]) / 1.0, 0.0, 1.0)


def wall_tables(track, limit, margin, reach=0.35, count=1024):
    """Per position and side, how much the body limit shrinks below `limit` to stay `margin` from the nearest wall
    within `reach` metres along the track (widths under 0.3 m in the track file are map noise)."""
    from sit_lmpc.track.walls import cleaned
    data = np.loadtxt(f"{track.filepath}_centerline.csv", delimiter=",", comments="#")
    points = data[:-1] if np.allclose(data[0, :2], data[-1, :2]) else data
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))))
    length = float(track.s_frame_max)
    s = s * length / (s[-1] + np.hypot(*(points[0, :2] - points[-1, :2])))
    centres = (np.arange(count) + 0.5) * length / count
    gap = np.abs(centres[:, None] - s[None])
    near = np.minimum(gap, length - gap) <= reach
    out = []
    for column in (3, 2):
        widths = cleaned(points[:, column], s, 1.0, 0.3, length)
        nearest = np.where(near, widths[None], np.inf).min(axis=1)
        out.append(limit - np.minimum(limit, nearest - margin))
    return length, out[0], out[1]


def safety_step_costs(states, config):
    """Per-step speed-cap and slip penalties on predicted Frenet states (..., H, 7)."""
    terms = {}
    if config.safety_speed_cap is not None and config.safety_speed_weight > 0:
        terms["speed"] = config.safety_speed_weight * jnp.clip((states[..., 3] - config.safety_speed_cap) / 0.5, 0., 1.)
    if config.safety_slip_weight > 0:
        terms["slip"] = config.safety_slip_weight * jnp.clip(
            (jnp.abs(states[..., 6]) - config.safety_slip_limit) / 0.1, 0., 1.)
    if getattr(config, "safety_heading_limit", None) is not None and config.safety_heading_weight > 0:
        terms["heading"] = config.safety_heading_weight * jnp.clip(
            (jnp.abs(states[..., 4]) - config.safety_heading_limit) / 0.2, 0., 1.)
    return terms


def total_safety(states, config, extra_cost=None):
    total = jnp.zeros(states.shape[:-1], states.dtype)
    for value in safety_step_costs(states, config).values():
        total = total + value
    if extra_cost is not None:
        total = total + extra_cost
    return jnp.where(jnp.isfinite(total), total, 0.)


def boundary_view(frenet, boundary):
    if boundary is None:
        return frenet
    walls = boundary[2] if len(boundary) > 2 else None
    view = with_footprint(frenet, boundary[0]) if walls is None else with_walls(frenet, boundary[0], walls)
    return with_margin(view, boundary[1])


def _reward_terms(previous, da, states, values, hull_distances, lambdas, config, fixed_density_cost=False,
                  extra_cost=None, boundary=None):
    states = boundary_view(states, boundary)
    valid = sample_validity(previous, da, states, values, hull_distances)
    terminal = jnp.zeros(config.horizon).at[-1].set(1)
    boundary = jnp.abs(jnp.where(valid[:, None], states[:, :, 1], 0.))
    r_boundary = unit_range(jnp.where(boundary > config.boundary_limit, boundary, 0), valid[:, None])
    r_safety = jnp.where(valid[:, None], total_safety(states, config, extra_cost), 0.)
    r_value = values.reshape(config.samples, -1)
    if config.mean_value:
        r_value = r_value.mean(axis=1, keepdims=True)
    r_value = unit_range(r_value, valid[:, None]) * terminal
    distance = jnp.where(
        valid & (hull_distances > config.safe_set_threshold),
        hull_distances - config.safe_set_threshold,
        0,
    )
    # Sigma NLL penalties already have fixed 0/1 boundaries. Batch
    # normalization would turn an all-saturated batch into zero penalty.
    hull_cost = distance if fixed_density_cost else unit_range(jnp.minimum(distance, config.safe_set_reward_limit), valid)
    r_hull = hull_cost[:, None] * terminal
    horizon_actions = (da + previous)[:, : config.horizon]
    action_changes = jnp.linalg.norm(horizon_actions[:, 1:] - horizon_actions[:, :-1], axis=-1)
    r_action = jnp.pad(action_changes, ((0, 0), (1, 0))) * config.action_rate_penalty
    r_action = r_action + jnp.abs(horizon_actions[:, :, 0]) * config.steering_rate_penalty
    reward = (
        r_value[None]
        - lambdas[:, 0, None, None] * r_hull[None]
        - lambdas[:, 1, None, None] * r_boundary[None]
        - r_action[None]
        - r_safety[None]
    )
    reward = jnp.where(valid[None, :, None], reward, -jnp.inf)
    return {"reward": reward, "value": r_value, "hull": r_hull, "boundary": r_boundary, "safety": r_safety,
            "valid": valid}


debug_reward_terms = jax.jit(_reward_terms, static_argnames=("config", "fixed_density_cost"))


@partial(jax.jit, static_argnames=("config", "fixed_density_cost"))
def propose(previous, da, states, values, hull_distances, lambdas, config, fixed_density_cost=False,
            extra_cost=None, boundary=None):
    terms = _reward_terms(previous, da, states, values, hull_distances, lambdas, config, fixed_density_cost,
                          extra_cost, boundary)
    w = weights(returns(terms["reward"]), config.temperature, config.damping, valid=terms["valid"][None, :, None])
    if len(previous) == config.horizon + 1:
        # u_H uses the terminal weights from the SAME sampled sequences.
        w = jnp.concatenate((w, w[:, :, -1:]), axis=2)
    noise = jnp.where(terms["valid"][:, None, None], da, 0.)
    return jnp.clip(previous + jnp.sum(w[:, :, :, None] * noise[None], axis=1), -1, 1)


@partial(jax.jit, static_argnames=("config",))
def safety_activity(states, sample_extra, candidate_frenet, candidate_extra, index, config):
    """Per safety term: share of sampled candidates it penalised, and whether it penalised the chosen plan."""
    sample_terms = dict(safety_step_costs(states, config), **sample_extra)
    candidate_terms = dict(safety_step_costs(candidate_frenet, config), **candidate_extra)
    return {name: (jnp.mean(jnp.any(sample_terms[name] > 0, axis=1)), jnp.any(candidate_terms[name][index] > 0))
            for name in sample_terms}


@partial(jax.jit, static_argnames=("config",))
def candidate_safety_total(candidate_frenet, ranked, cap, config):
    if isinstance(ranked, (tuple, list)):
        ranked = sum(ranked) if len(ranked) else None
    total = total_safety(candidate_frenet, config, ranked).sum(axis=1)
    if cap is not None:
        total = total + cap.sum(axis=1) * config.change_cap_rank_weight / 1000.0
    return total


@partial(jax.jit, static_argnames=("config", "clearance"))
def step_diagnostics(candidate_frenet, candidate_distances, terminal_values, unranked, cap, index, boundary,
                     previous, da, states, values, sample_distances, config, clearance):
    out = {}
    view = boundary_view(candidate_frenet, boundary)
    if clearance:
        safety_without = candidate_safety_total(candidate_frenet, unranked, cap, config)
        out["no_clearance_index"] = select_candidate(view, candidate_distances, config.boundary_limit,
                                                     config.safe_set_threshold, terminal_values, safety_without)[0]
    in_bounds = ~jnp.any(jnp.abs(view[:, :, 1]) > config.boundary_limit, axis=1)
    in_hull = candidate_distances <= config.safe_set_threshold
    out["step_summary"] = jnp.stack([jnp.sum(in_hull), jnp.sum(in_bounds), jnp.sum(in_hull & in_bounds),
                                     candidate_distances[index]])
    out["valid_sample_count"] = jnp.sum(sample_validity(previous, da, states, values, sample_distances))
    return out


@partial(jax.jit, static_argnames=("factors", "timestep", "accel_scale"))
def assemble_candidates(candidates, previous, speed, factors, timestep, accel_scale):
    previous = jnp.asarray(previous, candidates.dtype)[: candidates.shape[1]]
    count = len(factors)
    if count and len(candidates) > count + 1:
        plans = reduced_speed_plans_device(previous, jnp.asarray(speed, candidates.dtype), factors, timestep, accel_scale)
        candidates = candidates.at[-count - 1:-1].set(plans.astype(candidates.dtype))
    return candidates.at[-1].set(previous)


def padded_hull(hull, size):
    count = len(hull.mask)
    total = -(-count // size) * size
    equations = np.pad(np.asarray(hull.equations), ((0, total - count), (0, 0)))
    mask = np.pad(np.asarray(hull.mask), (0, total - count))
    return Hull(jax.device_put(equations), jax.device_put(mask))


@partial(jax.jit, static_argnames=("config", "track", "value_samples", "speed_factors", "timestep", "accel_scale"))
def merged_step(model, state, previous, sample_key, value_key, value_snapshot, hull, lambdas, boundary, indices,
                current_s, config, track, value_samples, speed_factors, timestep, accel_scale):
    cartesian, da, sampled_actions = sample_rollouts(model, state, previous, sample_key, config)
    states = to_frenet(track, cartesian, indices, current_s)
    lo, hi, finite = terminal_summary(states)
    values = predict_value(value_snapshot, states.reshape(-1, 7), value_key, value_samples)
    sample_distances = hull_distance(terminal_states(states), hull)
    candidates = propose(previous, da, states, values, sample_distances, lambdas, config, boundary=boundary)
    candidates = assemble_candidates(candidates, previous, state[3], speed_factors, timestep, accel_scale)
    trajectories, members, extra = model.rollout_with_costs(state, candidates[:, : config.horizon])
    candidate_frenet = to_frenet(track, trajectories, indices, current_s)
    candidate_distances = hull_distance(terminal_states(candidate_frenet), hull)
    return {"cartesian": cartesian, "da": da, "sampled_actions": sampled_actions, "states": states,
            "bounds": (lo, hi, finite), "values": values, "sample_distances": sample_distances,
            "candidates": candidates, "trajectories": trajectories, "members": members, "extra": extra,
            "candidate_frenet": candidate_frenet, "candidate_distances": candidate_distances}


@jax.jit
def terminal_states(frenet):
    return frenet[:, -1, :5]


@jax.jit
def shifted_plan(actions):
    return jnp.concatenate([actions[1:], jnp.zeros((1, 2), dtype=actions.dtype)])


def normalized_risk_cost(risk_probabilities, mode):
    """Normalize sampled risks; retain each step in all-state mode."""
    if mode == "all":
        return unit_range(risk_probabilities)
    if mode == "terminal":
        terminal_risk = unit_range(risk_probabilities[:, -1])
        return jnp.zeros_like(risk_probabilities).at[:, -1].set(terminal_risk)
    raise ValueError("risk mode must be all or terminal")


@partial(jax.jit, static_argnames=("config", "mode", "fixed_density_cost"))
def propose_with_risk(
    previous, da, states, values, hull_distances, risk_probabilities, lambdas, config, mode,
    fixed_density_cost=False, extra_cost=None, boundary=None,
):
    """Penalize each selected risk value; retain the separate cutoff gate."""
    terms = _reward_terms(previous, da, states, values, hull_distances, lambdas, config, fixed_density_cost,
                          extra_cost, boundary)
    risk_cost = normalized_risk_cost(risk_probabilities, mode)
    reward = terms["reward"] - lambdas[:, 2, None, None] * risk_cost[None]
    w = weights(returns(reward), config.temperature, config.damping, valid=terms["valid"][None, :, None])
    if len(previous) == config.horizon + 1:
        w = jnp.concatenate((w, w[:, :, -1:]), axis=2)
    noise = jnp.where(terms["valid"][:, None, None], da, 0.)
    return jnp.clip(previous + jnp.sum(w[:, :, :, None] * noise[None], axis=1), -1, 1)


@partial(jax.jit, static_argnames=("config", "mode", "fixed_density_cost"))
def propose_with_constraints(previous, da, states, values, hull_distances,
                             chance, risk, lambdas, config, mode, fixed_density_cost=False, extra_cost=None,
                             boundary=None):
    """Optional arguments are absent, not zero arrays or unused lambda columns."""
    terms = _reward_terms(previous, da, states, values, hull_distances, lambdas, config, fixed_density_cost,
                          extra_cost, boundary)
    reward = terms["reward"]
    column = 2
    if chance is not None:
        terminal = jnp.zeros(config.horizon, dtype=states.dtype).at[-1].set(1)
        # Path-level probabilities already lie in [0,1]; count each event once.
        reward -= lambdas[:, column, None, None] * chance["boundary"][None, :, None] * terminal
        reward -= lambdas[:, column + 1, None, None] * chance["terminal_hull"][None, :, None] * terminal
        column += 2
    if risk is not None:
        reward -= lambdas[:, column, None, None] * normalized_risk_cost(risk, mode)[None]
    w = weights(returns(reward), config.temperature, config.damping, valid=terms["valid"][None, :, None])
    if len(previous) == config.horizon + 1:
        w = jnp.concatenate((w, w[:, :, -1:]), axis=2)
    noise = jnp.where(terms["valid"][:, None, None], da, 0.)
    return jnp.clip(previous + jnp.sum(w[:, :, :, None] * noise[None], axis=1), -1, 1)


@partial(jax.jit, static_argnames=("config",))
def candidate_rollouts(model, state, candidates, config):
    return jax.vmap(lambda a: rollout(model, state, a, config.scan_rollout))(
        candidates[:, : config.horizon]
    )


@partial(jax.jit, static_argnames=("config",))
def candidate_predictions(model, state, candidates, config):
    return jax.vmap(lambda a: rollout_prediction(model, state, a, config.scan_rollout))(
        candidates[:, : config.horizon]
    )


@jax.jit
def endpoint_query_inputs(states, actions, action_scale):
    """Shared terminal (x_H, u_H) pairing for action-conditioned value/risk."""
    if actions.shape != (len(states), states.shape[1] + 1, 2):
        raise ValueError("endpoint queries require H+1 actions for H predicted states")
    return states[:, -1], actions[:, -1] * action_scale


@partial(jax.jit, static_argnames=("mean_value",))
def value_query_inputs(states, initial_frenet, actions, action_scale, mean_value):
    """Pair rollout states with NEXT controls, never with their incoming controls."""
    if mean_value:
        initial = jnp.broadcast_to(initial_frenet, (len(states), 1, 7))
        query = jnp.concatenate((initial, states[:, :-1]), axis=1)
        controls = actions[:, : states.shape[1]] * action_scale
    else:
        query, controls = endpoint_query_inputs(states, actions, action_scale)
    return query.reshape(-1, 7), controls.reshape(-1, 2)


def sampled_risk_diagnostic(snapshot, states, sampled_actions, action_scale):
    """Score x_1..x_H, using u_1..u_H for action-conditioned risk."""
    states = jnp.asarray(states)
    count, horizon = states.shape[:2]
    probabilities = rollout_risk_probabilities(snapshot, states, sampled_actions, action_scale)
    return jax.device_get(
        {
            "probabilities": probabilities,
            "frenet": states[:, :, :2],
            "generation": snapshot.generation,
            "input_mode": snapshot.input_mode,
        }
    )


def _rollout_risk_probabilities(snapshot, states, actions, action_scale):
    """Predict risk at x_1..x_H, paired with u_1..u_H when action-conditioned."""
    count, horizon = states.shape[:2]
    risk_actions = None
    if snapshot.input_mode == "state_action":
        if actions is None or actions.shape != (count, horizon + 1, 2):
            raise ValueError("action-conditioned risk needs H+1 sampled controls")
        risk_actions = (jnp.asarray(actions)[:, 1:] * action_scale).reshape(-1, 2)
    probabilities = predict_risk(snapshot, states.reshape(-1, 7), risk_actions).reshape(
        count, horizon
    )
    return probabilities


_compiled_rollout_risk = jax.jit(_rollout_risk_probabilities)


def rollout_risk_probabilities(snapshot, states, actions, action_scale):
    # Retain duck-typed diagnostic/testing snapshots without weakening the real path.
    function = _compiled_rollout_risk if isinstance(snapshot, RiskSnapshot) else _rollout_risk_probabilities
    return function(snapshot, states, actions, action_scale)


def _distribution_risk_probabilities(snapshot, scenarios, frenet, actions, action_scale):
    """Average per-step learned risks, not coordinates or time; no density twice."""
    count, members, horizon = frenet.shape[:3]
    member_actions = jnp.broadcast_to(actions[:, None], (count, members, *actions.shape[1:]))
    probabilities = _rollout_risk_probabilities(
        snapshot, frenet.reshape(count * members, horizon, 7),
        member_actions.reshape(count * members, *actions.shape[1:]), action_scale,
    ).reshape(count, members, horizon)
    probabilities = jnp.where(scenarios.valid, probabilities, 1.0)
    return jnp.sum(jnp.where(scenarios.weights[None, :, None] > 0,
                             scenarios.weights[None, :, None] * probabilities, 0), axis=1)


_compiled_distribution_risk = jax.jit(_distribution_risk_probabilities)


def distribution_risk_probabilities(snapshot, scenarios, frenet, actions, action_scale):
    function = _compiled_distribution_risk if isinstance(snapshot, RiskSnapshot) else _distribution_risk_probabilities
    return function(snapshot, scenarios, frenet, actions, action_scale)


def candidate_scores(frenet, hull_distances, boundary_limit, relaxation, terminal_values=None, safety=None):
    boundary = jnp.abs(frenet[:, :, 1])
    boundary_sum = jnp.where(boundary > boundary_limit, boundary, 0).sum(axis=1)
    violation = jnp.where(hull_distances > relaxation, hull_distances, 0)
    score = (boundary_sum + violation) * HARD_TIER
    if safety is not None:
        score = score + safety * 1000
    valid = (jnp.all(jnp.isfinite(frenet), axis=(1, 2))
             & jnp.isfinite(hull_distances) & jnp.isfinite(score))
    if terminal_values is not None:
        valid &= jnp.isfinite(terminal_values)
    return jnp.where(valid, score, jnp.inf), violation, boundary_sum, valid


@partial(jax.jit, static_argnames=("boundary_limit", "relaxation"))
def select_candidate(frenet, hull_distances, boundary_limit, relaxation, terminal_values=None, safety=None):
    """Least finite violation (track limits and safety penalties, then safe set), then first in ascending
    lambda-norm order."""
    score, violation, boundary_sum, _ = candidate_scores(
        frenet, hull_distances, boundary_limit, relaxation, terminal_values, safety
    )
    index = jnp.argmin(score)
    return index, violation[index], boundary_sum[index]


@partial(jax.jit, static_argnames=("boundary_limit", "relaxation"))
def select_value_candidate(frenet, hull_distances, boundary_limit, relaxation, rank_values, terminal_values=None,
                           safety=None):
    """Least finite violation as select_candidate, then the best value among the candidates tied at that score."""
    score, violation, boundary_sum, _ = candidate_scores(
        frenet, hull_distances, boundary_limit, relaxation, terminal_values, safety
    )
    best = jnp.min(score)
    tied = (score <= best) & jnp.isfinite(rank_values)
    index = jnp.where(jnp.any(tied), jnp.argmax(jnp.where(tied, rank_values, -jnp.inf)), jnp.argmin(score))
    return index, violation[index], boundary_sum[index]


@partial(jax.jit, static_argnames=("mode", "boundary_limit", "relaxation"))
def select_risk_candidate(
    frenet, hull_distances, risk_probabilities, cutoff, mode, boundary_limit, relaxation,
    terminal_values=None,
):
    """Gate risk, then use SIT's least-violation/first-lambda rule, even for Q values."""
    score, violation, boundary_sum, valid = candidate_scores(
        frenet, hull_distances, boundary_limit, relaxation, terminal_values
    )
    risk_score = jnp.max(risk_probabilities, axis=1) if mode == "all" else risk_probabilities[:, -1]
    feasible = valid & jnp.isfinite(risk_score) & (risk_score <= cutoff)
    gated_score = jnp.where(feasible, score, jnp.inf)
    feasible_index = jnp.argmin(gated_score)
    baseline_index = jnp.argmin(score)
    has_feasible = jnp.any(feasible)
    index = jnp.where(has_feasible, feasible_index, baseline_index)
    return index, violation[index], boundary_sum[index], risk_score[index], feasible.sum(), ~has_feasible


@jax.jit
def with_baseline(values, progress, grid, best):
    return values + jnp.interp(progress, grid, best).astype(values.dtype)


@partial(jax.jit, static_argnames=("config", "value_samples"))
def finish_candidates(frenet, distances, chance, risk, cutoff, terminal_values,
                      candidates, trajectories, members, probabilities, lambdas, config, safety=None, boundary=None,
                      rank_values=None, rank_query=None, value_samples=None):
    """Gate and gather on device; diagnostics do not trigger extra scalar fences. rank_query = (value snapshot, key)
    computes rank_values here, inside the same compiled call."""
    if rank_query is not None:
        snapshot, key, baseline = rank_query
        values = predict_value(snapshot, frenet.reshape(-1, 7), jax.random.fold_in(key, 7), value_samples)
        if baseline is not None:
            values = with_baseline(values, frenet.reshape(-1, 7)[:, 0], *baseline)
        values = values.reshape(frenet.shape[0], -1)
        rank_values = values.mean(axis=1) if config.mean_value else values[:, -1]
    frenet = boundary_view(frenet, boundary)
    finite_controls = jnp.all(jnp.isfinite(candidates), axis=(1, 2))
    finite_trajectories = jnp.all(jnp.isfinite(trajectories), axis=(1, 2))
    distances = jnp.where(finite_controls & finite_trajectories, distances, jnp.inf)
    _, _, _, finite = candidate_scores(frenet, distances, config.boundary_limit,
                                        config.safe_set_threshold, terminal_values)
    feasible_count = fallback = chosen_risk = None
    if chance is not None:
        index, hull, boundary, feasible_count, fallback, risk_scores = select_constrained_candidate(
            frenet, distances, chance, risk, cutoff,
            config.probabilistic_safety.boundary_threshold,
            config.probabilistic_safety.terminal_hull_threshold,
            config.risk_constraint.mode, config.boundary_limit,
            config.safe_set_threshold, terminal_values,
        )
        chosen_risk = risk_scores[index] if risk is not None else None
    elif risk is not None:
        index, hull, boundary, chosen_risk, feasible_count, fallback = select_risk_candidate(
            frenet, distances, risk, cutoff, config.risk_constraint.mode,
            config.boundary_limit, config.safe_set_threshold, terminal_values,
        )
    elif rank_values is not None:
        index, hull, boundary = select_value_candidate(
            frenet, distances, config.boundary_limit, config.safe_set_threshold, rank_values, terminal_values, safety,
        )
    else:
        index, hull, boundary = select_candidate(
            frenet, distances, config.boundary_limit, config.safe_set_threshold, terminal_values, safety,
        )
    chosen = {name: values[index] for name, values in chance.items()} if chance is not None else None
    chance_count = None if chance is None else jnp.sum(
        chance["available"]
        & (chance["boundary_upper"] <= config.probabilistic_safety.boundary_threshold)
        & (chance["terminal_hull_upper"] <= config.probabilistic_safety.terminal_hull_threshold)
    )
    risk_count = None if risk is None else jnp.sum(
        (jnp.max(risk, axis=1) if config.risk_constraint.mode == "all" else risk[:, -1]) <= cutoff
    )
    return {
        "index": index, "hull": hull, "boundary": boundary, "actions": candidates[index],
        "finite_candidate_count": jnp.sum(finite),
        "trajectory": trajectories[index], "lambdas": lambdas[index],
        "frenet": frenet[index] if config.plan_log else None,
        "terminal_value": None if terminal_values is None else terminal_values[index],
        "members": None if members is None else members[index], "probabilities": probabilities,
        "chosen_chance": chosen, "chosen_risk": chosen_risk,
        "feasible_count": feasible_count, "fallback": fallback,
        "chance_count": chance_count, "risk_count": risk_count,
        "minimum_boundary": None if chance is None else jnp.min(chance["boundary"]),
        "minimum_hull": None if chance is None else jnp.min(chance["terminal_hull"]),
    }


class LMPPI:
    def __init__(
        self,
        config,
        model,
        track,
        seed=0,
        value_samples=20,
        randomness=None,
        value_input_mode="state",
        risk_input_mode=None,
        scenario_provider=None,
        emit=lambda *args, **kwargs: None,
    ):
        self.config, self.model, self.track = config, model, track
        self.value_samples = value_samples
        self.key = jax.random.key(seed)
        self.randomness = randomness
        self.scenario_provider, self.emit = scenario_provider, emit
        self.value_input_mode, self.risk_input_mode = value_input_mode, risk_input_mode
        self.endpoint_action = value_input_mode == "state_action" and not config.mean_value
        self.actions = jnp.zeros(
            (config.horizon + int(self.endpoint_action), 2), dtype=model.params.dtype
        )
        grid = np.arange(config.lambda_count) * config.lambda_max / config.lambda_count
        lambdas = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        lambdas = lambdas[np.argsort(np.linalg.norm(lambdas, axis=1))]
        self.lambdas = jnp.asarray(lambdas, dtype=model.params.dtype)
        self.margins = boundary_margins(config)
        self.corners = None
        if getattr(config, "footprint_limits", False):
            from sit_lmpc.dynamics.st import PARAMETER_FIELDS
            raw = np.asarray(model.params, dtype=float)
            params = dict(zip(PARAMETER_FIELDS, raw)) if raw.shape == (len(PARAMETER_FIELDS),) else {}
            self.corners = footprint_corners(config.footprint_length or params.get("length", 0.58),
                                             config.footprint_width or params.get("width", 0.31),
                                             config.footprint_offset)
        self.boundary = None
        self.learned_laps = 0
        self.breakdown_log = []
        self.brake_counts = {"steps": 0, "chosen": 0, "previous_chosen": 0}
        self.speed_factors = tuple(getattr(config, "speed_diverse_factors", ()) or ())
        self.reduced_counts = {"steps": 0, "chosen": {str(f): 0 for f in self.speed_factors}}
        self.clearance_counts = {"steps": 0, "changed": 0}
        self.step_log = []
        self.plan_log = []
        self.merged_executables = {}
        self.brake_active = False
        if self.corners is not None or self.margins is not None:
            dtype = np.asarray(model.params).dtype if np.asarray(model.params).dtype.kind == "f" else np.float32
            self.boundary = (None if self.corners is None else jnp.asarray(self.corners, dtype),
                             None if self.margins is None else jnp.asarray(self.margins, dtype))
        if config.wall_limit_margin is not None:
            dtype = np.asarray(model.params).dtype if np.asarray(model.params).dtype.kind == "f" else np.float32
            walls = tuple(jnp.asarray(v, dtype)
                          for v in wall_tables(track, config.boundary_limit, config.wall_limit_margin))
            self.boundary = (*(self.boundary or (None, None)), walls)
        self.risk_lambdas = None
        self._lambda_tables = {(False, False): self.lambdas}
        self._warmed_terms = set()
        self._risk_warmed = False
        self._window_prediction = None
        self.density_snapshot = None
        self.density_calibration = None
        self._density_metadata_identity, self._density_metadata = None, {}
        self.hull_evaluator = (
            ImplicitHullEvaluator(config, len(lambdas), model.params.dtype)
            if config.safe_set_query == "implicit" else
            PrecompiledHullEvaluator(
                config.samples,
                len(lambdas),
                config.hull_bucket,
                config.hull_precompile_limit,
                model.params.dtype,
            )
            if config.hull_precompile
            else None
        )

    def precompile_hulls(self, emit=lambda *args, **kwargs: None, *, force=False):
        if not force and self.config.safe_set_query == "nf_density":
            return
        if self.hull_evaluator is not None and self.config.hull_precompile:
            self.hull_evaluator.precompile(emit)
            provider = self.scenario_provider
            if self.config.probabilistic_safety.enabled and provider is not None:
                members = provider.scenario_count
                counts = {self.config.samples * members}
                for count in configured_candidate_counts(self.config):
                    counts.add(count * members)
                    if getattr(provider, "uses_independent_verification", False):
                        counts.add(count * provider.verification_particles)
                self.hull_evaluator.precompile_many(counts, emit)
        # Optional term tables/kernels are warmed only once their inputs exist.

    def active_lambdas(self, chance_active, risk_active, *, force_hull=False):
        key = chance_active, risk_active
        if key not in self._lambda_tables:
            self._lambda_tables[key] = lambda_table(self.lambdas, self.config, *key)
        table = self._lambda_tables[key]
        if key == (False, True):
            self.risk_lambdas = table
        if (self.hull_evaluator is not None and self.config.hull_precompile
                and (force_hull or not (self.config.safe_set_query == "nf_density" and self.density_snapshot is not None))):
            self.hull_evaluator.ensure_batch(len(table), self.emit)
        fixed_density_cost = (not force_hull and self.density_snapshot is not None
                              and self.density_snapshot.fixed_penalty)
        proposal_options = {"fixed_density_cost": True} if fixed_density_cost else {}
        if self.boundary is not None:
            proposal_options["boundary"] = self.boundary
        warm_key = (*key, len(self.actions), fixed_density_cost)
        if warm_key not in self._warmed_terms:
            dtype = self.model.params.dtype
            sample_count, horizon = self.config.samples, self.config.horizon
            candidate_count = len(table)
            previous = jnp.zeros_like(self.actions)
            da = jnp.zeros((sample_count, len(previous), 2), dtype=dtype)
            states = jnp.zeros((sample_count, horizon, 7), dtype=dtype)
            value_count = sample_count if self.value_input_mode == "state_action" and not self.config.mean_value else sample_count * horizon
            values = jnp.zeros(value_count, dtype=dtype)
            risk = jnp.zeros((sample_count, horizon), dtype=dtype) if risk_active else None
            chance = {name: jnp.zeros(sample_count, dtype=dtype)
                      for name in ("boundary", "terminal_hull")} if chance_active else None
            if chance_active:
                proposed = propose_with_constraints(
                    previous, da, states, values, jnp.zeros(sample_count, dtype=dtype),
                    chance, risk, table, self.config, self.config.risk_constraint.mode,
                    **proposal_options,
                )
            elif risk_active:
                proposed = propose_with_risk(
                    previous, da, states, values, jnp.zeros(sample_count, dtype=dtype),
                    risk, table, self.config, self.config.risk_constraint.mode,
                    **proposal_options,
                )
            else:
                proposed = propose(previous, da, states, values,
                                   jnp.zeros(sample_count, dtype=dtype), table, self.config, **proposal_options)
            proposed.block_until_ready()
            state = jnp.asarray([0, 0, 0, 10, 0, 0, 0], dtype=dtype)
            jax.block_until_ready(candidate_predictions(self.model, state, proposed, self.config))
            candidate_states = jnp.zeros((candidate_count, horizon, 7), dtype=dtype)
            candidate_distances = jnp.zeros(candidate_count, dtype=dtype)
            candidate_risk = jnp.zeros((candidate_count, horizon), dtype=dtype) if risk_active else None
            if chance_active:
                candidate_chance = {
                    name: jnp.zeros(candidate_count, dtype=dtype)
                    for name in ("boundary", "terminal_hull", "boundary_upper", "terminal_hull_upper")
                }
                candidate_chance["available"] = jnp.ones(candidate_count, dtype=bool)
                checked = select_constrained_candidate(
                    candidate_states, candidate_distances, candidate_chance, candidate_risk, 0.5,
                    self.config.probabilistic_safety.boundary_threshold,
                    self.config.probabilistic_safety.terminal_hull_threshold,
                    self.config.risk_constraint.mode, self.config.boundary_limit,
                    self.config.safe_set_threshold,
                )
            elif risk_active:
                checked = select_risk_candidate(
                    candidate_states, candidate_distances, candidate_risk, 0.5,
                    self.config.risk_constraint.mode, self.config.boundary_limit,
                    self.config.safe_set_threshold,
                )
            else:
                checked = select_candidate(candidate_states, candidate_distances,
                                           self.config.boundary_limit,
                                           self.config.safe_set_threshold)
            jax.block_until_ready(checked)
            jax.block_until_ready(finish_candidates(
                candidate_states, candidate_distances,
                candidate_chance if chance_active else None, candidate_risk,
                0.5 if risk_active else None,
                jnp.zeros(candidate_count, dtype=dtype)
                if self.value_input_mode == "state_action" and not self.config.mean_value else None,
                proposed, candidate_states,
                jnp.zeros((candidate_count, len(self.model.weights), horizon, 7), dtype=dtype)
                if hasattr(self.model, "weights") else None,
                self.model.weights if hasattr(self.model, "weights") else None,
                table, self.config, boundary=self.boundary,
                rank_values=jnp.zeros(candidate_count, dtype=dtype)
                if (getattr(self.config, "final_pick", "lambda") == "value" and not chance_active and not risk_active
                    and self.value_input_mode != "state") else None,
            ))
            self._warmed_terms.add(warm_key)
            self._risk_warmed |= risk_active
            self.emit(
                "probabilistic_safety_warmed" if chance_active else
                "risk_constraint_warmed" if risk_active else "controller_kernels_warmed",
                candidates=candidate_count,
                mode=self.config.risk_constraint.mode,
            )
        return table

    def evaluate_hull(self, states, hull):
        if isinstance(hull, DensitySnapshot):
            return density_penalty(hull, states)
        if self.config.safe_set_query == "nf_density":
            raise ValueError("nf_density cannot score a geometric safe set")
        if self.hull_evaluator is None:
            result = hull_distance(states, hull)
        else:
            # The runner calls this before driving; direct users can warm explicitly.
            self.precompile_hulls(force=True)
            result = self.hull_evaluator.evaluate(states, hull)
        return result

    def evaluate_safe_set_check(self, states, hull):
        if isinstance(hull, DensitySnapshot):
            if hull.relaxation_cutoff is not None:
                return density_violation(hull, states)
            raise ValueError("independent NF relaxation requires a bound but its calibrated bound is missing")
        return self.evaluate_hull(states, hull)

    def scenarios(self, provider, state, actions, key, indices, current_s, members=None, anchor=None, supplied=None):
        if supplied is not None:
            scenarios = supplied
        elif members is not None and getattr(provider, "can_reuse", lambda model: False)(self.model):
            scenarios = provider.from_members(members)
        else:
            scenarios = provider.rollout(
                state, actions[:, :self.config.horizon], key=key, scan=self.config.scan_rollout
            )
        count = len(scenarios.weights) if supplied is not None else provider.scenario_count
        expected = (len(actions), count, self.config.horizon, 7)
        if (scenarios.states.shape != expected or scenarios.valid.shape != expected[:-1]
                or scenarios.weights.shape != (count,)
                or scenarios.valid.dtype != jnp.bool_):
            raise ValueError("scenario provider returned incompatible trajectory/weight/mask shapes")
        if scenarios.probability_error_bound is not None:
            error_bound = jnp.asarray(scenarios.probability_error_bound, dtype=scenarios.states.dtype)
            if error_bound.shape != ():
                raise ValueError("scenario probability error bound must be a scalar")
            scenarios = scenarios.replace(probability_error_bound=error_bound)
        finite = jnp.all(jnp.isfinite(scenarios.states), axis=-1)
        # Mask placeholders before track lookup; a NaN may otherwise poison all
        # progress coordinates, including independent valid scenarios.
        sanitized = jnp.where((finite & scenarios.valid)[..., None], scenarios.states, state)
        frenet = to_frenet(self.track, sanitized, indices, current_s,
                           self.config.projection_block_size)
        if anchor is not None and hasattr(self.track, "s_frame_max"):
            length = self.track.s_frame_max
            progress = anchor[:, None, :, 0]
            delta = frenet[..., 0] - progress
            # All branches use the same lifted lap frame as the selected hull.
            frenet = frenet.at[..., 0].set(progress + (delta + length / 2) % length - length / 2)
        frenet = jnp.where(finite[..., None], frenet, jnp.nan)
        return scenarios, frenet

    def chance(self, scenarios, frenet, hull, *, empirical=False):
        # Reuse the original bounded N-query hull executables for each member;
        # no new hull-facet or N*M executables for every belief update.
        if self.config.safe_set_query == "nf_density" and not isinstance(hull, DensitySnapshot):
            raise ValueError("nf_density cannot score a geometric safe set")
        if isinstance(hull, DensitySnapshot):
            queries = frenet[:, :, -1, :5].reshape(-1, 5)
            distances = self.evaluate_safe_set_check(queries, hull).reshape(frenet.shape[:2])
        elif self.hull_evaluator is not None:
            queries = frenet[:, :, -1, :5].reshape(-1, 5)
            distances = self.hull_evaluator.evaluate_many(queries, hull).reshape(frenet.shape[:2])
        else:
            distances = jnp.stack([
                self.evaluate_hull(frenet[:, member, -1, :5], hull)
                for member in range(frenet.shape[1])
            ], axis=1)
        error = scenarios.probability_error_bound
        if empirical:
            # Proposals or an explicitly selected empirical planning-sample gate.
            # No added margin here does not mean zero sampling error: empirical
            # final diagnostics report confidence/error/upper bounds as None.
            error = jnp.asarray(0, dtype=frenet.dtype)
        elif error is None:
            error = jnp.asarray(jnp.nan, dtype=frenet.dtype)
        return chance_probabilities(
            frenet, scenarios.valid, scenarios.weights, distances, error,
            self.config.boundary_limit, self.config.safe_set_threshold,
        )

    def first_lap_cost(self, frenet):
        limit = getattr(self.config, "first_lap_speed", None)
        if limit is None:
            return None
        if self.learned_laps >= self.config.first_lap_speed_laps:
            limit = 1e3
        return speed_over_limit(frenet, jnp.asarray(limit, frenet.dtype))

    def memory_cap_cost(self, frenet, safe_set):
        tagger = getattr(safe_set, "memory_tagger", None)
        if tagger is None:
            return None
        if tagger.device_caps is None or tagger.device_caps.dtype != frenet.dtype:
            tagger.device_caps = jnp.asarray(np.where(np.isfinite(tagger.caps), tagger.caps, 1e3), frenet.dtype)
        return turn_over_limit(frenet, tagger.device_caps, float(tagger.track_length), float(tagger.stretch),
                               int(tagger.count))

    def change_cap_cost(self, frenet, safe_set, weights=None):
        """Per-step cost above the change monitor's per-stretch speed caps (safe set v2 speed reaction)."""
        monitor = getattr(safe_set, "change_monitor", None)
        if monitor is None or not np.isfinite(monitor.caps).any():
            return None
        caps = jnp.asarray(np.where(np.isfinite(monitor.caps), monitor.caps, 1e3), frenet.dtype)
        idx = jnp.floor(frenet[..., 0] / monitor.stretch).astype(jnp.int32) % monitor.count
        cost = jnp.clip((frenet[..., 3] - caps[idx]) / 0.5, 0.0, 1.0)
        if weights is not None:
            cost = cost * jnp.asarray(weights, frenet.dtype)[idx]
        return cost

    def with_brake_candidates(self, candidates, safe_set, frenet_state, state):
        monitor = getattr(safe_set, "change_monitor", None)
        count = int(getattr(self.config, "change_brake_candidates", 0))
        self.brake_active = False
        if monitor is None or monitor.scope != "evidence" or count <= 0 or len(candidates) <= count:
            return candidates
        speed = float(state[3])
        if not monitor.strong_ahead(frenet_state[0], speed * self.config.horizon * self.model.timestep, speed):
            return candidates
        if len(candidates) <= count + 1 + len(self.speed_factors):
            return candidates
        profiles = np.asarray([[-1.0, -1.0], [-0.7, -0.7], [-0.4, -0.4], [-1.0, 0.0]])[:count]
        length = candidates.shape[1]
        half = length // 2
        accel = np.concatenate([np.repeat(profiles[:, :1], half, axis=1),
                                np.repeat(profiles[:, 1:], length - half, axis=1)], axis=1)
        steer = jnp.broadcast_to(candidates[0, :, 0], (len(profiles), length))
        brake = jnp.stack([steer, jnp.asarray(accel, candidates.dtype)], axis=-1)
        self.brake_active = True
        self.brake_counts["steps"] += 1
        tail = 1 + len(self.speed_factors)
        return candidates.at[-len(profiles) - tail:-tail].set(brake)

    def with_reduced_speed(self, candidates, previous, state):
        count = len(self.speed_factors)
        if not count or len(candidates) <= count + 1:
            return candidates
        plans = reduced_speed_plans_device(jnp.asarray(previous, candidates.dtype)[: candidates.shape[1]],
                                           jnp.asarray(state[3], candidates.dtype), self.speed_factors,
                                           float(self.model.timestep), float(np.asarray(self.model.action_scale)[1]))
        self.reduced_counts["steps"] += 1
        return candidates.at[-count - 1:-1].set(jnp.asarray(plans, candidates.dtype))

    def value_inputs(self, states, value_snapshot, safe_set):
        if value_snapshot.input_mode != "state_tag":
            return states
        monitor = safe_set.change_monitor
        tags = jnp.asarray(monitor.query_tags(), states.dtype)
        idx = jnp.floor(states[:, 0] / monitor.stretch).astype(jnp.int32) % monitor.count
        return jnp.concatenate([states, tags[idx][:, None]], axis=1)

    def candidate_values(self, frenet, terminal_values, value_snapshot, value_key, safe_set):
        """Value of each final-pick candidate for planner.final_pick = value, with the sampling objective's query
        (mean over the plan's states or the terminal state); state_action uses the terminal Q when available."""
        if value_snapshot.input_mode == "state_action":
            return terminal_values
        flat = frenet.reshape(-1, 7)
        values = predict_value(value_snapshot, self.value_inputs(flat, value_snapshot, safe_set),
                               jax.random.fold_in(value_key, 7), self.value_samples)
        if getattr(safe_set, "value_records", None):
            values = jnp.mean(jnp.stack([jnp.interp(flat[:, 0], jnp.asarray(s, flat.dtype), jnp.asarray(t, flat.dtype))
                                         for s, t in safe_set.value_records]), axis=0).astype(values.dtype)
        values = values.reshape(frenet.shape[0], -1)
        return values.mean(axis=1) if self.config.mean_value else values[:, -1]

    def change_cap_weights(self, safe_set, rank):
        monitor = getattr(safe_set, "change_monitor", None)
        if monitor is None or monitor.scope != "evidence":
            return None
        return monitor.rank_mask() if rank else monitor.sample_weights()

    def candidate_breakdown(self, frenet, distances, extra, safety, terminal_values, safe_set, value_snapshot,
                            value_key):
        view = boundary_view(frenet, self.boundary)
        score = candidate_scores(view, distances, self.config.boundary_limit, self.config.safe_set_threshold,
                                 terminal_values, safety)[0]
        offset = jnp.abs(view[:, :, 1])
        out = {"score": score, "mean_speed": frenet[:, :, 3].mean(axis=1), "max_speed": frenet[:, :, 3].max(axis=1),
               "boundary": jnp.where(offset > self.config.boundary_limit, offset, 0).sum(axis=1),
               "max_body_offset": offset.max(axis=1),
               "hull": jnp.where(distances > self.config.safe_set_threshold, distances, 0), "safety": safety}
        for name, value in dict(safety_step_costs(frenet, self.config), **extra).items():
            out["term_" + name] = jnp.reshape(value, (len(frenet), -1)).sum(axis=1)
        out["max_abs_slip"] = jnp.abs(frenet[:, :, 6]).max(axis=1)
        if "clearance" in extra:
            out["max_clearance_cost"] = jnp.reshape(extra["clearance"], (len(frenet), -1)).max(axis=1)
        monitor = getattr(safe_set, "change_monitor", None)
        if monitor is not None:
            caps = jnp.asarray(np.where(np.isfinite(monitor.caps), monitor.caps, 1e3), frenet.dtype)
            idx = jnp.floor(frenet[..., 0] / monitor.stretch).astype(jnp.int32) % monitor.count
            out["max_over_cap"] = (frenet[..., 3] - caps[idx]).max(axis=1)
        if terminal_values is not None:
            out["value"] = terminal_values
        elif getattr(safe_set, "value_records", None):
            progress = frenet[:, -1, 0]
            out["value"] = jnp.mean(jnp.stack([jnp.interp(progress, jnp.asarray(s, progress.dtype),
                                                          jnp.asarray(t, progress.dtype))
                                               for s, t in safe_set.value_records]), axis=0)
        else:
            out["value"] = predict_value(value_snapshot, self.value_inputs(frenet[:, -1], value_snapshot, safe_set),
                                         value_key, self.value_samples).reshape(len(frenet), -1).mean(axis=1)
        return out

    def model_safety_costs(self, state, actions):
        """Model-side safety checks (RSSM): LiDAR clearance and the crash-risk head, from one latent rollout."""
        if getattr(self.model, "clearance_weight", 0.0) > 0 or getattr(self.model, "risk_weight", 0.0) > 0:
            return dict(self.model.latent_costs(state, actions))
        return {}

    def unavailable(self, reason, **metrics):
        if self.config.probabilistic_safety.fallback == "stop":
            raise SafetyStop("unavailable", detail=reason, **metrics)
        return {"probabilistic_safety_status": "unavailable", "chance_fallback": True,
                "chance_fallback_policy": "sit_conservative",
                "chance_unavailable_reason": reason, **metrics}

    def speculation(self, safe_set, frenet_state, speed, density_active, geometry_metrics):
        speculative = window = identity = current_s = None
        if not density_active and self.config.safe_set_selection == "predicted_window" and hasattr(safe_set, "speculate"):
            current_s = float(frenet_state[0])
            identity = (safe_set.signature,
                        id(getattr(self.model, "posterior_mean", None)),
                        id(getattr(self.model, "posterior_factor", None)),
                        id(self.model.bank) if isinstance(self.model, STEnsemble)
                        else id(self.model.functions.model) if hasattr(self.model, "functions")
                        else id(self.model.params))
            estimate = (current_s + speed * self.config.horizon * self.model.timestep,) * 2
            if self._window_prediction is not None:
                old_identity, old_s, old_bounds = self._window_prediction
                shift = current_s - old_s
                if identity == old_identity and abs(shift) <= max(5., speed * self.model.timestep * 4):
                    estimate = (old_bounds[0] + shift, old_bounds[1] + shift)
            lo, hi = safe_set.window(estimate, speed)
            margin = self.config.safe_set_window_margin
            window = lo - margin, hi + margin
            try:
                speculative = safe_set.speculate(window, self.model.params.dtype)
            except ValueError:
                geometry_metrics["safe_set_speculation"] = "construction_failed"
        return speculative, window, identity, current_s

    def merged_static(self):
        return dict(config=self.config, track=self.track, value_samples=self.value_samples,
                    speed_factors=tuple(self.speed_factors), timestep=float(self.model.timestep),
                    accel_scale=float(np.asarray(self.model.action_scale)[1]))

    def run_merged(self, state, previous, sample_key, value_key, value_snapshot, hull, indices, current_s):
        args = (self.model, state, previous, sample_key, value_key, value_snapshot, hull,
                self.active_lambdas(False, False, force_hull=True), self.boundary, indices, current_s)
        executable = self.merged_executables.get(len(hull.mask))
        if executable is not None:
            try:
                return executable(*args)
            except (TypeError, ValueError) as error:
                self.merged_executables.pop(len(hull.mask))
                self.emit("merged_step_fallback", faces=len(hull.mask), reason=str(error)[:200])
        return merged_step(*args, **self.merged_static())

    def warm_step(self, state, frenet_state, value_snapshot, safe_set, **options):
        """One full update on real inputs, then the planner as it was before: every kernel the first learned step
        needs is compiled while the car stands still, and the next real update is unchanged by it."""
        kept = {name: getattr(self, name) for name in ("actions", "endpoint_action", "_window_prediction", "model",
                                                         "scenario_provider", "brake_active") if hasattr(self, name)}
        lengths = {name: len(getattr(self, name)) for name in ("step_log", "plan_log", "breakdown_log")
                   if hasattr(self, name)}
        counts = {name: {k: (dict(v) if isinstance(v, dict) else v) for k, v in getattr(self, name).items()}
                  for name in ("brake_counts", "reduced_counts", "clearance_counts") if hasattr(self, name)}
        own_key = self.key
        streams = None if self.randomness is None else (self.randomness.key, self.randomness.host.bit_generator.state)
        started = time.perf_counter()
        try:
            self.update(state, frenet_state, value_snapshot, safe_set, **options)
        finally:
            for name, value in kept.items():
                setattr(self, name, value)
            for name, length in lengths.items():
                del getattr(self, name)[length:]
            for name, value in counts.items():
                setattr(self, name, value)
            self.key = own_key
            if streams is not None:
                self.randomness.key, self.randomness.host.bit_generator.state = streams
        return time.perf_counter() - started

    def warm_merged(self, value_snapshot, state, frenet_state, blocks=(1, 2)):
        if not getattr(self.config.dynamics, "rssm_merged_step", False) or not isinstance(
                self.hull_evaluator, PrecompiledHullEvaluator):
            return
        started = time.perf_counter()
        dtype = self.model.params.dtype
        size = self.hull_evaluator.sizes[-1]
        snapshot = inference_snapshot(value_snapshot)
        state = jnp.asarray(state, dtype)
        previous = shifted_plan(self.actions)
        keys = jax.random.split(jax.random.key(0))
        indices = jnp.asarray(self.track.get_s_search_range(frenet_state[0], self.config.search_points))
        for count in blocks:
            hull = Hull(jnp.zeros((count * size, 6), dtype), jnp.zeros(count * size, bool))
            args = (self.model, state, previous, keys[0], keys[1], snapshot, hull,
                    self.active_lambdas(False, False, force_hull=True), self.boundary, indices, frenet_state[0])
            executable = merged_step.lower(*args, **self.merged_static()).compile()
            jax.block_until_ready(executable(*args))
            self.merged_executables[count * size] = executable
        self.emit("merged_step_warmed", blocks=list(blocks), faces_per_block=size,
                  seconds=time.perf_counter() - started)

    def merge_ready(self, safe_set, density_active, distribution_needed, chance_active, risk_active, value_snapshot):
        return (getattr(self.config.dynamics, "rssm_merged_step", False)
                and getattr(self.config, "first_lap_speed", None) is None
                and getattr(self.model, "variant", None) == "latent" and hasattr(self.model, "rollout_with_costs")
                and (getattr(self.model, "clearance_weight", 0.0) > 0 or getattr(self.model, "risk_weight", 0.0) > 0)
                and not hasattr(self.model, "resample")
                and not density_active and not distribution_needed and not chance_active and not risk_active
                and not self.endpoint_action and value_snapshot.input_mode == "state"
                and not getattr(self.config.dynamics, "rssm_sample_clearance", True)
                and getattr(safe_set, "change_monitor", None) is None
                and not getattr(safe_set, "value_records", None) and self.config.value_source == "network"
                and self.config.safe_set_selection == "predicted_window" and hasattr(safe_set, "speculate")
                and isinstance(self.hull_evaluator, PrecompiledHullEvaluator))

    def update(
        self,
        state,
        frenet_state,
        value_snapshot,
        safe_set,
        capture_debug=False,
        risk_snapshot=None,
        risk_cutoff=None,
        capture_risk=False,
    ):
        if value_snapshot is None:
            raise ValueError("learned controller requires a completed value snapshot")
        baseline = None
        if self.config.value_source == "stored_laps_plus_network":
            grid, best = safe_set.value_baseline(int(value_snapshot.generation))
            baseline = (jnp.asarray(grid, self.model.params.dtype), jnp.asarray(best, self.model.params.dtype))
        value_snapshot = inference_snapshot(value_snapshot)
        risk_snapshot = inference_snapshot(risk_snapshot)
        geometry_metrics = {}
        density_active = self.config.safe_set_query == "nf_density" and self.density_snapshot is not None
        if self.config.safe_set_query == "nf_density":
            if not density_active:
                raise ValueError(
                    "nf_density is selected but no fitted density snapshot is available; "
                    "the selected safe-set method will not be replaced."
                )
            if density_active and self._density_metadata_identity is not self.density_snapshot:
                self._density_metadata = dict(
                    safe_set_density_generation=int(self.density_snapshot.generation),
                    safe_set_density_cutoff=float(self.density_snapshot.cutoff),
                    safe_set_density_global_cutoff=float(self.density_snapshot.cutoff),
                    safe_set_density_calibration=self.config.safe_set_density.calibration,
                    safe_set_density_nll_min=float(self.density_snapshot.cutoff),
                    **{f"safe_set_density_{key}": value for key, value in
                       density_method_metadata(self.config.safe_set_density).items()},
                    safe_set_density_relaxation_cutoff=float(relaxation_cutoff(self.density_snapshot)),
                    safe_set_density_penalty_transform=("log1p" if self.density_snapshot.penalty_kind == "log1p" else "linear"),
                    safe_set_density_penalty_scale=float(self.density_snapshot.penalty_scale))
                if self.config.safe_set_density.method == "sigma":
                    # The sigma zero reference is a quantile, not the NLL minimum.
                    self._density_metadata.pop("safe_set_density_nll_min")
                if self.density_snapshot.fixed_penalty:
                    self._density_metadata["safe_set_density_upper_cutoff"] = float(
                        self.density_snapshot.cutoff + self.density_snapshot.penalty_scale)
                self._density_metadata_identity = self.density_snapshot
            geometry_metrics.update(safe_set_query_active="nf_density", **self._density_metadata)
        # The runner supplies host measurements. Preserve them before casting.
        state_host = np.asarray(jax.device_get(state), dtype=float)
        speed = max(float(state_host[3]), 1.0)
        if isinstance(self.hull_evaluator, ImplicitHullEvaluator):
            self.hull_evaluator.reset_statistics()
        risk_active = self.config.risk_constraint.enabled and risk_cutoff is not None
        risk_distribution = self.config.risk_constraint.evaluation == "distribution"
        chance_active = self.config.probabilistic_safety.enabled
        provider = self.scenario_provider  # Freeze this belief for the entire update.
        empirical_chance = getattr(provider, "chance_estimation", None) == "planning_samples"
        independent_verification = (
            hasattr(provider, "verification_rollout")
            and getattr(provider, "uses_independent_verification", True)
        )
        chance_metrics = {}
        risk_unavailable_reason = None
        if risk_active:
            if risk_snapshot is None or risk_cutoff.get("status") != "ready":
                raise ValueError("active risk constraint requires a ready model/cutoff pair")
            if risk_cutoff.get("generation") != risk_snapshot.generation:
                raise ValueError("risk cutoff generation differs from risk model")
            cutoff = float(risk_cutoff["threshold"])
            if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
                raise ValueError("risk cutoff must be a finite probability")
        if provider is None:
            if chance_active:
                chance_metrics = self.unavailable("dynamics_distribution_unavailable")
                chance_active = False
            if risk_active and risk_distribution:
                risk_active = False
                risk_unavailable_reason = "dynamics_distribution_unavailable"
        diagnostic_risk = risk_snapshot is not None and (capture_risk or capture_debug)
        needs_endpoint = (
            value_snapshot.input_mode == "state_action" and not self.config.mean_value
            or risk_active and risk_snapshot.input_mode == "state_action"
        )
        # Inspection must not extend the policy's persistent action horizon.
        diagnostic_endpoint = (
            diagnostic_risk and risk_snapshot.input_mode == "state_action" and not needs_endpoint
        )
        device = jax.devices()[0]
        self.actions = jax.device_put(self.actions, device)
        dropping_endpoint = self.endpoint_action and not needs_endpoint
        retained_previous = self.actions[1:] if dropping_endpoint else None
        if needs_endpoint and not self.endpoint_action:
            self.actions = jnp.pad(self.actions, ((0, 1), (0, 0)))
        elif self.endpoint_action and not needs_endpoint:
            self.actions = self.actions[:self.config.horizon]
        self.endpoint_action = needs_endpoint
        state = jax.device_put(jnp.asarray(state, dtype=self.model.params.dtype), device)
        previous = retained_previous if dropping_endpoint else shifted_plan(self.actions)
        if self.randomness is None:
            self.key, sample_key, value_key = jax.random.split(self.key, 3)
        else:
            sample_key, value_key = self.randomness.next_two_keys()
        if hasattr(self.model, "resample"):
            self.model = self.model.resample(jax.random.fold_in(sample_key, 73))
            if provider is not None:
                provider = provider.with_model(self.model)
                self.scenario_provider = provider
        distribution_needed = chance_active or risk_active and risk_distribution
        shared_members = None
        speculation = merged = None
        if self.merge_ready(safe_set, density_active, distribution_needed, chance_active, risk_active, value_snapshot):
            speculation = self.speculation(safe_set, frenet_state, speed, density_active, geometry_metrics)
            hull_guess = speculation[0][2] if speculation[0] is not None else None
            padded = (padded_hull(hull_guess, self.hull_evaluator.sizes[-1])
                      if isinstance(hull_guess, Hull) else None)
            if padded is not None:
                merged = self.run_merged(
                    state, previous, sample_key, value_key, value_snapshot, padded,
                    jnp.asarray(self.track.get_s_search_range(frenet_state[0], self.config.search_points)),
                    frenet_state[0])
        if merged is not None:
            cartesian, da, sampled_actions = merged["cartesian"], merged["da"], merged["sampled_actions"]
        elif distribution_needed and getattr(provider, "can_reuse", lambda model: False)(self.model):
            cartesian, shared_members, da, sampled_actions = sample_predictions(
                self.model, state, previous, sample_key, self.config
            )
        else:
            cartesian, da, sampled_actions = sample_rollouts(
                self.model, state, previous, sample_key, self.config
            )
        sample_extra = (self.model_safety_costs(state, sampled_actions[:, : self.config.horizon])
                        if getattr(self.config.dynamics, "rssm_sample_clearance", True) else {})
        if speculation is None:
            speculation = self.speculation(safe_set, frenet_state, speed, density_active, geometry_metrics)
        speculative, window, identity, current_s = speculation
        merged_accepted = False
        indices = jnp.asarray(
            self.track.get_s_search_range(frenet_state[0], self.config.search_points)
        )
        states = merged["states"] if merged is not None else to_frenet(self.track, cartesian, indices, frenet_state[0])
        sample_weights = self.change_cap_weights(safe_set, rank=False)
        stretch_cap = self.change_cap_cost(states, safe_set, sample_weights)
        if stretch_cap is not None:
            scale = 1.0 if sample_weights is not None else self.config.change_cap_sample_weight
            sample_extra = dict(sample_extra, stretch_cap=scale * stretch_cap)
        first_lap = self.first_lap_cost(states)
        if first_lap is not None:
            sample_extra = dict(sample_extra, first_lap=first_lap)
        memory_cap = self.memory_cap_cost(states, safe_set)
        if memory_cap is not None:
            sample_extra = dict(sample_extra, memory_cap=memory_cap)
        extra_cost = sum(sample_extra.values()) if sample_extra else None
        scenario_key = jax.random.fold_in(sample_key, 17) if distribution_needed else None
        sample_scenarios = sample_frenet = sample_chance = None
        if distribution_needed:
            sample_scenarios, sample_frenet = self.scenarios(
                provider, state, sampled_actions, scenario_key, indices, frenet_state[0], shared_members, states
            )
            if not bool(jnp.all(distribution_availability(
                sample_frenet, sample_scenarios.valid, sample_scenarios.weights
            ))):
                if chance_active:
                    chance_metrics = self.unavailable("invalid_sample_scenarios", **provider.metadata)
                    chance_active = False
                if risk_active and risk_distribution:
                    risk_active = False
                    risk_unavailable_reason = "invalid_sample_scenarios"
                distribution_needed = False
        if density_active and self.config.safe_set_density.calibration == "local":
            lo, hi, finite = jax.device_get(terminal_summary(states))
            if not finite:
                raise FloatingPointError("nonfinite learned-controller samples")
            cache = self.density_calibration
            if cache is not None and cache.snapshot is self.density_snapshot:
                local_hull, calibration_metrics = cache.select(
                    safe_set, (float(lo), float(hi)), speed, self.config.safe_set_density
                )
            else:
                local_hull, calibration_metrics = None, dict(
                    safe_set_density_calibration="local",
                    safe_set_density_calibration_status="missing_or_stale_calibration",
                )
            geometry_metrics.update(calibration_metrics)
            if local_hull is None:
                reason = calibration_metrics["safe_set_density_calibration_status"]
                raise ValueError(
                    f"nf_density local calibration is unavailable: {reason}; "
                    "the selected safe-set method will not be replaced."
                )
        if density_active:
            # Freeze one calibration pair for samples, proposals and all scenarios.
            hull = local_hull if self.config.safe_set_density.calibration == "local" else self.density_snapshot
            selected, reference = safe_set.arrays() if capture_debug else (np.empty((0, 8)), None)
        elif hasattr(safe_set, "select_bounds"):
            lo, hi, finite = jax.device_get(merged["bounds"] if merged is not None else terminal_summary(states))
            if not finite:
                raise FloatingPointError("nonfinite learned-controller samples")
            bounds = float(lo), float(hi)
            needed = safe_set.window(bounds, speed)
            if (speculative is not None and speculative[-1] == safe_set.signature
                    and window[0] <= needed[0] and needed[1] <= window[1]):
                selected, reference, hull, rng_state, _ = speculative
                safe_set.rng.bit_generator.state = rng_state
                geometry_metrics["safe_set_speculation"] = "accepted"
                merged_accepted = merged is not None
            else:
                selected, reference = safe_set.select_bounds(bounds, speed)
                hull = build_safe_geometry(selected[:, :5], self.config, dtype=self.model.params.dtype)
                if window is not None:
                    geometry_metrics.setdefault("safe_set_speculation", "window_miss")
            if window is not None:
                self._window_prediction = identity, current_s, bounds
                geometry_metrics.update(safe_set_window_min=window[0], safe_set_window_max=window[1],
                                        safe_set_actual_min=needed[0], safe_set_actual_max=needed[1])
        else:
            # Preserve duck-typed/custom selectors; only built-in selection uses bounds.
            terminals = np.asarray(jax.device_get(states[:, -1, :5]))
            if not np.isfinite(terminals).all():
                raise FloatingPointError("nonfinite learned-controller samples")
            selected, reference = safe_set.select(terminals, speed)
            hull = build_safe_geometry(selected[:, :5], self.config, dtype=self.model.params.dtype)
        if merged is not None:
            values = merged["values"]
        elif value_snapshot.input_mode == "state_action":
            value_states, value_actions = value_query_inputs(
                states,
                jnp.asarray(frenet_state, dtype=states.dtype),
                sampled_actions,
                self.model.action_scale,
                self.config.mean_value,
            )
            values = predict_value(
                value_snapshot, value_states, value_key, self.value_samples, value_actions
            )
        else:
            values = predict_value(
                value_snapshot, self.value_inputs(states.reshape(-1, 7), value_snapshot, safe_set), value_key,
                self.value_samples
            )
            if getattr(safe_set, "value_records", None):
                progress = states.reshape(-1, 7)[:, 0]
                values = jnp.mean(jnp.stack([jnp.interp(progress, jnp.asarray(s, progress.dtype),
                                                        jnp.asarray(t, progress.dtype))
                                             for s, t in safe_set.value_records]), axis=0).astype(values.dtype)
            elif baseline is not None:
                values = with_baseline(values, states.reshape(-1, 7)[:, 0], *baseline)
        density_normalization = None
        if (isinstance(hull, DensitySnapshot) and hull.fixed_penalty
                and self.config.safe_set_density.penalty_normalization == "sample_max"):
            valid = sample_validity(previous, da, states, values, jnp.zeros(self.config.samples))
            hull, sample_distances, density_normalization = sample_normalized_density(hull, states[:, -1, :5], valid)
        elif merged_accepted:
            sample_distances = merged["sample_distances"]
        else:
            sample_distances = self.evaluate_hull(terminal_states(states), hull)
        sample_risk = None
        risk_started = time.perf_counter() if risk_active else None
        if chance_active:
            sample_chance = self.chance(
                sample_scenarios, sample_frenet, hull,
                empirical=hasattr(provider, "verification_rollout"),
            )
            if not bool(jnp.all(sample_chance["available"])):
                chance_metrics = self.unavailable("probability_estimate_unavailable", **provider.metadata)
                chance_active = False
                sample_chance = None
        if risk_active:
            sample_risk = (
                distribution_risk_probabilities(
                    risk_snapshot, sample_scenarios, sample_frenet, sampled_actions, self.model.action_scale
                ) if risk_distribution else rollout_risk_probabilities(
                    risk_snapshot, states, sampled_actions, self.model.action_scale
                )
            )
            if not bool(jnp.all(jnp.isfinite(sample_risk))):
                raise FloatingPointError("nonfinite sampled risk probabilities")
        active_lambdas = self.active_lambdas(chance_active, risk_active,
                                           force_hull=not isinstance(hull, DensitySnapshot))
        fixed_density_cost = isinstance(hull, DensitySnapshot) and hull.fixed_penalty
        proposal_options = {"fixed_density_cost": True} if fixed_density_cost else {}
        if extra_cost is not None:
            proposal_options["extra_cost"] = extra_cost
        if self.boundary is not None:
            proposal_options["boundary"] = self.boundary
        if chance_active:
            candidates = propose_with_constraints(
                previous, da, states, values, sample_distances,
                {name: sample_chance[name] for name in ("boundary", "terminal_hull")},
                sample_risk, active_lambdas, self.config, self.config.risk_constraint.mode,
                **proposal_options,
            )
        elif risk_active:
            candidates = propose_with_risk(
                previous, da, states, values, sample_distances, sample_risk,
                active_lambdas, self.config, self.config.risk_constraint.mode,
                **proposal_options,
            )
        elif merged_accepted:
            candidates = merged["candidates"]
        else:
            candidates = propose(
                previous, da, states, values, sample_distances, active_lambdas, self.config,
                **proposal_options
            )
        candidates = self.with_brake_candidates(candidates, safe_set, frenet_state, state)
        if self.speed_factors and len(candidates) > len(self.speed_factors) + 1:
            self.reduced_counts["steps"] += 1
        if not merged_accepted:
            candidates = assemble_candidates(candidates, previous, state[3], tuple(self.speed_factors),
                                             float(self.model.timestep), float(np.asarray(self.model.action_scale)[1]))
        fused = (getattr(self.model, "variant", None) == "latent" and hasattr(self.model, "rollout_with_costs")
                 and (getattr(self.model, "clearance_weight", 0.0) > 0 or getattr(self.model, "risk_weight", 0.0) > 0))
        if merged_accepted:
            trajectories, member_trajectories = merged["trajectories"], merged["members"]
            candidate_extra = dict(merged["extra"])
        elif fused:
            trajectories, member_trajectories, candidate_extra = self.model.rollout_with_costs(
                state, candidates[:, : self.config.horizon])
            candidate_extra = dict(candidate_extra)
        else:
            trajectories, member_trajectories = candidate_predictions(self.model, state, candidates, self.config)
        candidate_frenet = (merged["candidate_frenet"] if merged_accepted
                            else to_frenet(self.track, trajectories, indices, frenet_state[0]))
        if not fused:
            candidate_extra = self.model_safety_costs(state, candidates[:, : self.config.horizon])
        candidate_cap = self.change_cap_cost(candidate_frenet, safe_set, self.change_cap_weights(safe_set, rank=True))
        if candidate_cap is not None:
            candidate_extra = dict(candidate_extra, stretch_cap=candidate_cap)
        candidate_first_lap = self.first_lap_cost(candidate_frenet)
        if candidate_first_lap is not None:
            candidate_extra = dict(candidate_extra, first_lap=candidate_first_lap)
        candidate_memory_cap = self.memory_cap_cost(candidate_frenet, safe_set)
        if candidate_memory_cap is not None:
            candidate_extra = dict(candidate_extra, memory_cap=candidate_memory_cap)
        soft = () if getattr(self.config.dynamics, "rssm_risk_rank", False) else SOFT_TERMS
        ranked = [value for name, value in candidate_extra.items() if name not in soft and name != "stretch_cap"]
        candidate_safety = candidate_safety_total(candidate_frenet, tuple(ranked), candidate_cap, self.config)
        candidate_distances = (merged["candidate_distances"] if merged_accepted
                               else self.evaluate_safe_set_check(terminal_states(candidate_frenet), hull))
        candidate_scenarios = scenario_frenet = candidate_chance = verified_scenarios = None
        if chance_active or risk_active and risk_distribution:
            candidate_scenarios, scenario_frenet = self.scenarios(
                provider, state, candidates, scenario_key, indices, frenet_state[0], member_trajectories, candidate_frenet
            )
            distribution_valid = bool(jnp.all(distribution_availability(
                scenario_frenet, candidate_scenarios.valid, candidate_scenarios.weights
            )))
            if not distribution_valid:
                if chance_active:
                    chance_metrics = self.unavailable("invalid_candidate_scenarios", **provider.metadata)
                    chance_active = False
                if risk_active and risk_distribution:
                    # Scoring/gating is unavailable; do not pretend it is zero.
                    risk_active = False
                    risk_unavailable_reason = "invalid_candidate_scenarios"
            if chance_active:
                verified_scenarios, verification_frenet = candidate_scenarios, scenario_frenet
                if independent_verification:
                    # Candidate controls and hull are fixed before this reserved IID batch.
                    verified_scenarios, verification_frenet = self.scenarios(
                        provider, state, candidates, None, indices, frenet_state[0],
                        anchor=candidate_frenet,
                        supplied=provider.verification_rollout(
                            state, candidates[:, :self.config.horizon],
                            planning_key=scenario_key,
                            validation_key=jax.random.fold_in(sample_key, 91),
                        ),
                    )
                candidate_chance = self.chance(
                    verified_scenarios, verification_frenet, hull, empirical=empirical_chance
                )
                if not bool(jnp.all(candidate_chance["available"])):
                    chance_metrics = self.unavailable("candidate_probability_estimate_unavailable", **provider.metadata)
                    chance_active = False
                    candidate_chance = None
        terminal_values = None
        if value_snapshot.input_mode == "state_action" and not self.config.mean_value:
            query_states, query_actions = endpoint_query_inputs(
                candidate_frenet, candidates, self.model.action_scale
            )
            terminal_values = predict_value(
                value_snapshot,
                query_states,
                jax.random.fold_in(value_key, 1),
                self.value_samples,
                query_actions,
            )
        rank_values = rank_query = None
        if getattr(self.config, "final_pick", "lambda") == "value" and not chance_active and not risk_active:
            if value_snapshot.input_mode == "state" and not getattr(safe_set, "value_records", None):
                rank_query = (value_snapshot, value_key, baseline)
            else:
                rank_values = self.candidate_values(candidate_frenet, terminal_values, value_snapshot, value_key,
                                                    safe_set)
        candidate_risk = None
        if risk_active:
            candidate_risk = (
                distribution_risk_probabilities(
                    risk_snapshot, candidate_scenarios, scenario_frenet, candidates, self.model.action_scale
                ) if risk_distribution else rollout_risk_probabilities(
                    risk_snapshot, candidate_frenet, candidates, self.model.action_scale
                )
            )
            if not bool(jnp.all(jnp.isfinite(candidate_risk))):
                raise FloatingPointError("nonfinite candidate risk probabilities")
        packet = finish_candidates(
            candidate_frenet, candidate_distances, candidate_chance if chance_active else None,
            candidate_risk if risk_active else None, cutoff if risk_active else None,
            terminal_values, candidates, trajectories,
            member_trajectories if hasattr(self.model, "weights") else None,
            self.model.weights if hasattr(self.model, "weights") else None,
            active_lambdas, self.config, candidate_safety, boundary=self.boundary, rank_values=rank_values,
            rank_query=rank_query, value_samples=self.value_samples if rank_query is not None else None,
        )
        clearance = "clearance" in candidate_extra and not chance_active and not risk_active
        unranked = [value for name, value in candidate_extra.items()
                    if name not in soft and name not in ("stretch_cap", "clearance")]
        packet.update(step_diagnostics(candidate_frenet, candidate_distances, terminal_values,
                                       tuple(unranked), candidate_cap, packet["index"],
                                       self.boundary, previous, da, states, values, sample_distances,
                                       self.config, clearance))
        if getattr(self.config, "change_breakdown", False):
            packet["breakdown"] = self.candidate_breakdown(
                candidate_frenet, candidate_distances, candidate_extra, candidate_safety, terminal_values,
                safe_set, value_snapshot, value_key)
        packet["safety_activity"] = safety_activity(
            states, sample_extra, candidate_frenet, candidate_extra, packet["index"], self.config)
        if density_normalization is not None:
            packet["density_normalization"] = density_normalization
        # Keep the chosen horizon device-resident. Download all required fields once.
        if isinstance(self.hull_evaluator,ImplicitHullEvaluator):
            packet["implicit_hull_diagnostics"] = self.hull_evaluator.diagnostics()
        retained_actions = packet["actions"]
        packet, host_hull_mask, error_bound, memory = jax.device_get((
            packet, hull.mask,
            verified_scenarios.probability_error_bound
            if chance_active and not empirical_chance else None,
            (getattr(self.model, "h", None), getattr(self.model, "s", None)) if self.config.plan_log else (None, None),
        ))
        index, ss_violation, boundary_violation = packet["index"], packet["hull"], packet["boundary"]
        summary = np.asarray(packet["step_summary"], float)
        self.step_log.append([float(frenet_state[0]), float(state_host[3]), *summary.tolist(), float(int(index)),
                              float(packet.get("no_clearance_index", -1))])
        if self.config.plan_log:
            self.plan_log.append({"state": np.asarray(state_host, np.float64), "index": int(index),
                              "lambdas": np.asarray(packet["lambdas"], np.float64),
                              "actions": np.asarray(packet["actions"], np.float64),
                              "trajectory": np.asarray(packet["trajectory"], np.float64),
                              "frenet": np.asarray(packet["frenet"], np.float64),
                              "h": None if memory[0] is None else np.asarray(memory[0], np.float32),
                              "s": None if memory[1] is None else np.asarray(memory[1], np.float32)})
        if "no_clearance_index" in packet:
            self.clearance_counts["steps"] += 1
            self.clearance_counts["changed"] += int(int(packet["no_clearance_index"]) != int(index))
        last = candidates.shape[0] - 1
        reduced = len(self.speed_factors)
        if int(index) == last:
            self.brake_counts["previous_chosen"] += 1
        elif reduced and last - reduced <= int(index) < last:
            self.reduced_counts["chosen"][str(self.speed_factors[int(index) - (last - reduced)])] += 1
        elif self.brake_active and int(index) >= last - reduced - int(getattr(self.config, "change_brake_candidates", 0)):
            self.brake_counts["chosen"] += 1
        if "breakdown" in packet:
            monitor = getattr(safe_set, "change_monitor", None)
            self.breakdown_log.append(dict(
                {name: np.asarray(value) for name, value in packet["breakdown"].items()},
                index=int(index), s=float(frenet_state[0]), speed=float(state[3]),
                cap_here=float(monitor.cap_at(frenet_state[0])) if monitor is not None else np.inf))
        actions, trajectory, lambdas = packet["actions"], packet["trajectory"], packet["lambdas"]
        terminal_value = packet["terminal_value"]
        valid_sample_count, finite_candidate_count = int(packet["valid_sample_count"]), int(packet["finite_candidate_count"])
        if not valid_sample_count or not finite_candidate_count:
            raise FloatingPointError(
                f"learned controller has {valid_sample_count}/{self.config.samples} valid samples and "
                f"{finite_candidate_count}/{len(candidates)} finite candidates; "
                f"speed={float(state[3]):.4g} m/s"
            )
        if density_normalization is not None:
            geometry_metrics.update({name: float(value) for name, value in packet["density_normalization"].items()})
            geometry_metrics["safe_set_density_penalty_normalization"] = "sample_max"
        geometry_metrics.update({key: np.asarray(value).item()
            for key, value in packet.get("implicit_hull_diagnostics", {}).items()})
        model_trajectories, probabilities = packet["members"], packet["probabilities"]
        chosen_risk, feasible_count, fallback = packet["chosen_risk"], packet["feasible_count"], packet["fallback"]
        if chance_active:
            count, used_fallback = feasible_count, fallback
            if used_fallback and self.config.probabilistic_safety.fallback == "stop":
                raise SafetyStop(
                    "no_feasible_candidate", feasible_candidates=int(count),
                    boundary_threshold=self.config.probabilistic_safety.boundary_threshold,
                    terminal_hull_threshold=self.config.probabilistic_safety.terminal_hull_threshold,
                    minimum_boundary_probability=float(packet["minimum_boundary"]),
                    minimum_terminal_hull_probability=float(packet["minimum_hull"]),
                    **provider.metadata,
                )
            chosen = packet["chosen_chance"]
            chance_metrics = {
                "probabilistic_safety_status": "no_feasible_candidate" if used_fallback else "active",
                "chance_fallback": bool(used_fallback),
                "chance_fallback_policy": "sit_conservative" if used_fallback else None,
                "boundary_probability": float(chosen["boundary"]),
                "terminal_hull_probability": float(chosen["terminal_hull"]),
                # Empirical gates use raw fractions, not statistical upper bounds.
                "boundary_probability_upper": None if empirical_chance else float(chosen["boundary_upper"]),
                "terminal_hull_probability_upper": None if empirical_chance else float(chosen["terminal_hull_upper"]),
                "boundary_probability_threshold": self.config.probabilistic_safety.boundary_threshold,
                "terminal_hull_probability_threshold": self.config.probabilistic_safety.terminal_hull_threshold,
                "chance_feasible_candidates": int(packet["chance_count"]),
                "joint_feasible_candidates": int(count),
                "chance_probability_error_bound": None if empirical_chance else float(error_bound),
                **provider.metadata,
            }
            if not used_fallback and (
                not bool(chosen["available"])
                or chosen["boundary_upper"] > self.config.probabilistic_safety.boundary_threshold
                or chosen["terminal_hull_upper"] > self.config.probabilistic_safety.terminal_hull_threshold
            ):
                raise AssertionError("selected optimized sequence exceeds probability thresholds")
        if not np.isfinite(actions).all() or not np.isfinite(trajectory).all():
            raise FloatingPointError("nonfinite learned-controller candidate")
        if terminal_value is not None and not np.isfinite(terminal_value):
            raise FloatingPointError("nonfinite learned-controller terminal value")
        risk_metrics = {}
        if risk_active:
            # This is the final, already rerolled weighted candidate; do not
            # infer its feasibility from the originally sampled paths.
            if not bool(fallback) and float(chosen_risk) > cutoff:
                raise AssertionError("selected risk candidate exceeds its cutoff")
            risk_failed = float(chosen_risk) > cutoff
            risk_metrics = {
                "risk_constraint_status": "no_feasible_candidate" if risk_failed else "active",
                "risk_generation": int(risk_snapshot.generation),
                "risk_cutoff": cutoff,
                "risk_mode": self.config.risk_constraint.mode,
                "risk_evaluation": self.config.risk_constraint.evaluation,
                "risk_score": float(chosen_risk),
                "risk_violation": max(float(chosen_risk) - cutoff, 0.0),
                "risk_feasible_candidates": int(packet["risk_count"]),
                "risk_fallback": risk_failed,
                "risk_constraint_seconds": time.perf_counter() - risk_started,
                **(provider.metadata if risk_distribution else {}),
            }
        elif self.config.risk_constraint.enabled:
            risk_metrics = {"risk_constraint_status": "unavailable",
                            "risk_unavailable_reason": risk_unavailable_reason or "model_or_cutoff_unavailable"}
        self.actions = retained_actions
        diagnostic_actions = sampled_actions
        if diagnostic_endpoint:
            # Reuse the folded endpoint draw without advancing the policy RNG.
            _, extended_actions = sample_actions(
                jnp.pad(previous, ((0, 1), (0, 0))), sample_key, self.config
            )
            diagnostic_actions = jnp.concatenate(
                (sampled_actions, extended_actions[:, -1:]), axis=1
            )
        risk = None
        if diagnostic_risk:
            risk = (
                jax.device_get(
                    {
                        "probabilities": sample_risk,
                        "frenet": states[:, :, :2],
                        "generation": risk_snapshot.generation,
                        "input_mode": risk_snapshot.input_mode,
                    }
                )
                if risk_active
                else sampled_risk_diagnostic(
                    risk_snapshot, states, diagnostic_actions, self.model.action_scale
                )
            )
        debug = None
        if capture_debug:
            # Returning extra arrays from propose can change GPU fusion/rounding.
            # Keep the policy kernel identical and recompute only deterministic
            # plot terms from this update; never resample or overwrite candidates.
            terms = debug_reward_terms(
                previous, da, states, values, sample_distances, active_lambdas, self.config, **proposal_options
            )
            debug_reward = terms["reward"][index]
            if risk_active:
                debug_reward = debug_reward - float(lambdas[-1]) * normalized_risk_cost(
                    sample_risk, self.config.risk_constraint.mode
                )
            if chance_active:
                terminal = jnp.zeros(self.config.horizon, dtype=states.dtype).at[-1].set(1)
                debug_reward -= (float(lambdas[2]) * sample_chance["boundary"]
                                 + float(lambdas[3]) * sample_chance["terminal_hull"])[:, None] * terminal
            debug_weights = weights(returns(debug_reward), self.config.temperature, self.config.damping,
                                    valid=terms["valid"][:, None])
            scores, ss, boundaries, finite = candidate_scores(
                candidate_frenet, candidate_distances, self.config.boundary_limit,
                self.config.safe_set_threshold, terminal_values,
            )
            finite &= (jnp.all(jnp.isfinite(candidates), axis=(1, 2))
                       & jnp.all(jnp.isfinite(trajectories), axis=(1, 2)))
            debug_endpoint_action = actions[-1]
            if diagnostic_endpoint:
                terminal_weights = weights(
                    debug_reward[:, -1], self.config.temperature, self.config.damping, axis=0,
                    valid=terms["valid"],
                )
                debug_endpoint_action = jnp.clip(jnp.sum(
                    terminal_weights[:, None] * diagnostic_actions[:, -1], axis=0
                ), -1, 1)
            debug = jax.device_get(
                {
                    "states": states,
                    "sample_cartesian": cartesian,
                    "valid_samples": terms["valid"],
                    "safe_set": selected,
                    "candidate_states": candidate_frenet,
                    "candidate_cartesian": trajectories,
                    "candidate_actions": candidates,
                    "candidate_scores": jnp.where(finite, scores, jnp.inf),
                    "candidate_safe_set": ss,
                    "candidate_boundary_sum": boundaries,
                    "candidate_valid": finite,
                    "sample_actions": sampled_actions[:, : self.config.horizon],
                    "previous_actions": previous[: self.config.horizon],
                    "proposal_previous": previous,
                    "proposal_noise": da,
                    "proposal_values": values,
                    "proposal_lambdas": active_lambdas,
                    "planning_state": state,
                    "planning_frenet": jnp.asarray(frenet_state, state.dtype),
                    "planning_s": jnp.asarray(frenet_state[0], state.dtype),
                    "planning_search_indices": indices,
                    "chosen_actions": self.actions[: self.config.horizon],
                    **(
                        {
                            "sample_endpoint_actions": diagnostic_actions[:, -1],
                            "chosen_endpoint_action": debug_endpoint_action,
                        }
                        if self.endpoint_action or diagnostic_endpoint
                        else {}
                    ),
                    "chosen_states": candidate_frenet[index],
                    "candidate_boundary": jnp.where(
                        jnp.abs(candidate_frenet[:, :, 1]) > self.config.boundary_limit,
                        jnp.abs(candidate_frenet[:, :, 1]),
                        0,
                    ),
                    "reward": debug_reward,
                    "sample_weights": debug_weights,
                    "value": terms["value"],
                    "hull": terms["hull"],
                    "boundary": terms["boundary"],
                    **(
                        {"risk_probabilities": sample_risk, "candidate_risk": candidate_risk}
                        if risk_active else {}
                    ),
                    **({"sample_chance": sample_chance, "candidate_chance": candidate_chance}
                       if chance_active else {}),
                    **({
                        "sample_nll": density_scores(hull, states[:, -1, :5]),
                        "candidate_nll": density_scores(hull, candidate_frenet[:, -1, :5]),
                        "safe_set_nll": (density_scores(hull, jnp.asarray(selected[:, :5], state.dtype))
                                         if len(selected) else jnp.zeros(0, state.dtype)),
                        "density_cutoff": hull.cutoff,
                        "density_relaxation_cutoff": relaxation_cutoff(hull),
                        "density_upper": jnp.asarray(geometry_metrics.get("safe_set_density_upper_cutoff",
                                                                          hull.cutoff + hull.penalty_scale), state.dtype),
                        "density_penalty_scale": hull.penalty_scale,
                        "density_penalty_normalizer": jnp.asarray(hull.penalty_normalizer, state.dtype),
                        "density_offset": hull.offset,
                        "density_scale": hull.scale,
                        **({"density_window": jnp.asarray([hull.window_min, hull.window_max])}
                           if hasattr(hull, "window_min") else {}),
                    } if isinstance(hull, DensitySnapshot) else {}),
                }
            )
            debug["risk_mode"] = self.config.risk_constraint.mode
            debug["safe_set_selection_speed"] = speed
            debug["sample_hull_distances"] = np.asarray(jax.device_get(sample_distances))
        return PlannerResult(
            actions[0],
            trajectory,
            reference,
            float(ss_violation),
            float(boundary_violation),
            tuple(map(float, lambdas)),
            {
                "candidate": int(index),
                "invalid_samples": self.config.samples - valid_sample_count,
                "nonfinite_candidates": len(candidates) - finite_candidate_count,
                "safe_set_query": self.config.safe_set_query,
                "hull_facets": int(host_hull_mask.sum()) if self.config.safe_set_query=="facets" else None,
                "hull_padded_facets": len(hull.mask) if self.config.safe_set_query=="facets" else None,
                **({"hull_points":int(host_hull_mask.sum()),"hull_padded_points":len(hull.mask)}
                   if self.config.safe_set_query=="implicit" else {}),
                "value_generation": int(value_snapshot.generation),
                **({"terminal_value": float(terminal_value)} if terminal_value is not None else {}),
                **risk_metrics,
                **chance_metrics,
                **geometry_metrics,
                "safety_activity": {name: (float(share), bool(chosen))
                                    for name, (share, chosen) in packet["safety_activity"].items()},
                "lambda_terms": ["hull", "boundary"]
                + (["chance_boundary", "chance_hull"] if sample_chance is not None else [])
                + (["risk"] if sample_risk is not None else []),
            },
            debug,
            risk,
            model_trajectories,
            probabilities,
        )
