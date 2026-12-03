"""Gym bridge whose speed control behaves like the real car's motor controller: the same gain (SPEED_GAIN, 1/s) for speeding up
and braking, and commands followed in wheel speed, so a wheel speed that reads high also makes the car drive slower than
commanded. Same arguments as f1tenth_gym_ros.gym_bridge. Used by scripts/car_dryrun.sh when SPEED_GAIN is set.
"""
import os, sys
import f1tenth_gym.envs.action as action
import f1tenth_gym_ros.gym_bridge as bridge
gain = float(os.environ["SPEED_GAIN"])
drive_action = bridge.GymBridge._drive_action
def follow(speed, current_speed, max_a, max_v, min_v):
    return gain * (speed - current_speed)
def wheel_command(self, drive):
    steer, speed = drive_action(self, drive)
    return steer, speed / self.sensor["wheel_scale"]
action.pid_accl = follow
bridge.GymBridge._drive_action = wheel_command
bridge.main(sys.argv)
