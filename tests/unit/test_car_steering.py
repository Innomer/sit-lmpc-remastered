import math
import threading
import time
from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from sit_lmpc.adapters.ros_car import RosCar
from sit_lmpc.adapters.ros_f1tenth import f1tenth_vehicle_parameters


def car(**settings):
    robot = RosCar.__new__(RosCar)
    robot.sent = []
    robot.car = SimpleNamespace(max_speed=7.0, wheel_speed_scale=1.0, steering_scale=1.0, steering_ramp=True, tyre_slip=True, pose_lag=0.1,
                                imu_topic="", **settings)
    robot.simulation = SimpleNamespace(ros=SimpleNamespace(actuation_delay=0.2))
    robot.params = f1tenth_vehicle_parameters(1.0489)
    robot.wheelbase = robot.params["lf"] + robot.params["lr"]
    robot.timestep, robot.dtype, robot.delay_steps = 0.1, np.float32, 2
    robot.lock, robot.running = threading.Lock(), True
    robot.delta, robot.delta_target, robot.delta_time, robot.ramp = 0.0, 0.0, None, None
    robot.steering_log, robot.delta_history = deque(maxlen=500), deque()
    robot.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 0)))
    robot.drive_type = lambda: SimpleNamespace(header=SimpleNamespace(stamp=0), drive=SimpleNamespace())
    robot.drive_pub = SimpleNamespace(publish=lambda m: robot.sent.append((m.drive.steering_angle, m.drive.speed)))
    return robot


def test_ramp_sends_the_angles_the_model_assumes_and_a_stop_ends_it():
    robot = car()
    thread = threading.Thread(target=robot._ramp_steering, daemon=True)
    thread.start()
    robot._drive(0.1, 3.0, True)
    time.sleep(0.16)
    angles = np.asarray([angle for angle, _ in robot.sent])
    assert robot.sent[0][0] == 0.0 and len(angles) > 4
    assert np.all(np.diff(angles) >= 0) and angles[-1] == pytest.approx(0.1)
    assert np.max(np.diff(angles)) < 0.09
    assert {speed for _, speed in robot.sent} == {3.0}
    robot._drive(0.0, 3.0, True)
    time.sleep(0.03)
    robot._drive(robot.delta_target, 0.0)
    count = len(robot.sent)
    time.sleep(0.1)
    assert len(robot.sent) == count and robot.sent[-1][1] == 0.0
    robot.running = False
    thread.join()


def test_a_command_from_an_old_ramp_is_not_sent():
    robot = car()
    robot._drive(0.1, 3.0, True)
    old = robot.ramp
    robot._drive(0.0, 0.0)
    count = len(robot.sent)
    robot._publish(0.05, 3.0, old)
    assert len(robot.sent) == count


def test_acting_steering_is_the_angle_sent_one_delay_ago():
    robot = car()
    robot.steering_log.extend([(1.0, 0.01), (1.1, 0.02), (1.2, 0.03)])
    assert robot._acting_steering(1.31) == 0.02
    assert robot._acting_steering(1.45) == 0.03


def test_tyre_slip_is_the_steady_turn_slip_of_the_model():
    from sit_lmpc.config import ExperimentConfig
    from dataclasses import replace
    from sit_lmpc.dynamics.st import STModel, rollout

    base = ExperimentConfig()
    model = STModel.from_vehicle(f1tenth_vehicle_parameters(1.0489), replace(base.simulation, backend="car"))
    state = np.array([0, 0, 0.1, 3.6, 0, 0, 0], np.float32)
    end = np.asarray(rollout(model, state, np.zeros((20, 2), np.float32))[-1])
    robot = car()
    robot.speed, robot.yaw_rate, robot.yaw = float(end[3]), float(end[5]), None
    robot.odom = SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0), orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))))
    assert end[5] > 0.5
    assert robot._measured()[6] == pytest.approx(float(end[6]), abs=0.005)
    robot.car.tyre_slip = False
    robot.steering_log.append((0.0, 0.1))
    assert robot._measured()[6] == pytest.approx(math.atan(robot.params["lr"] / robot.wheelbase * math.tan(0.1)), abs=1e-5)


def test_steering_scale_divides_only_the_angle_sent_to_the_car():
    robot = car()
    robot.car.steering_scale = 1.3
    robot._publish(0.13, 2.0)
    assert robot.sent[-1] == pytest.approx((0.1, 2.0))
    assert robot.steering_log[-1][1] == pytest.approx(0.13)
