"""Gym bridge that holds every drive message back by BRIDGE_DELAY_MESSAGES messages (lockstep: 20 messages = 0.2 s of simulation
time), for sim runs with a command delay but no planning time. Same arguments as f1tenth_gym_ros.gym_bridge.
"""
import os, sys
from collections import deque
from ackermann_msgs.msg import AckermannDriveStamped
import f1tenth_gym_ros.gym_bridge as bridge
count = int(os.environ["BRIDGE_DELAY_MESSAGES"])
drive, reset = bridge.GymBridge.drive_callback, bridge.GymBridge.ego_reset_callback
def delayed(self, msg):
    queue = self.__dict__.setdefault("held_commands", deque())
    queue.append(msg)
    drive(self, queue.popleft() if len(queue) > count else AckermannDriveStamped())
def cleared(self, msg):
    self.__dict__.setdefault("held_commands", deque()).clear()
    reset(self, msg)
bridge.GymBridge.drive_callback, bridge.GymBridge.ego_reset_callback = delayed, cleared
bridge.main(sys.argv)
