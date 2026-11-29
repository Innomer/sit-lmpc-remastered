"""Test relay: holds AckermannDriveStamped messages from /drive_raw for a fixed time, then publishes them on /drive (the real
car's actuation delay, for ROS-sim dry runs). Used by scripts/car_dryrun.sh when DRIVE_DELAY is set.
    python scripts/drive_delay_relay.py 0.2
"""
import sys, time
from collections import deque
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
delay = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
rclpy.init()
node = rclpy.create_node("drive_delay_relay")
out = node.create_publisher(AckermannDriveStamped, "/drive", 10)
queue = deque()
node.create_subscription(AckermannDriveStamped, "/drive_raw", lambda m: queue.append((time.monotonic(), m)), 10)
def flush():
    now = time.monotonic()
    while queue and now - queue[0][0] >= delay:
        out.publish(queue.popleft()[1])
node.create_timer(0.005, flush)
rclpy.spin(node)
