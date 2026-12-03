"""Test relay: holds AckermannDriveStamped messages from /drive_raw for a fixed time, then publishes them on /drive (the real
car's actuation delay, for ROS-sim dry runs). Used by scripts/car_dryrun.sh when DRIVE_DELAY is set. The second value delays
the speed separately (default: same as the steering).
    python scripts/drive_delay_relay.py 0.2 0.0
"""
import sys, time
from collections import deque
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
steering_delay = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
speed_delay = float(sys.argv[2]) if len(sys.argv) > 2 else steering_delay
rclpy.init()
node = rclpy.create_node("drive_delay_relay")
out = node.create_publisher(AckermannDriveStamped, "/drive", 10)
steering_queue, speed_queue = deque(), deque()
command = AckermannDriveStamped()
def receive(msg):
    now = time.monotonic()
    steering_queue.append((now, msg.drive.steering_angle))
    speed_queue.append((now, msg.drive.speed))
    flush()
def flush():
    now = time.monotonic()
    changed = False
    while steering_queue and now - steering_queue[0][0] >= steering_delay:
        command.drive.steering_angle = steering_queue.popleft()[1]
        changed = True
    while speed_queue and now - speed_queue[0][0] >= speed_delay:
        command.drive.speed = speed_queue.popleft()[1]
        changed = True
    if changed:
        out.publish(command)
node.create_subscription(AckermannDriveStamped, "/drive_raw", receive, 10)
node.create_timer(0.005, flush)
rclpy.spin(node)
