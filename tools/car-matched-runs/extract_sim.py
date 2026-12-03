"""Pull the timing-relevant topics of a car bag into one npz (run with the ROS Python: source /opt/ros/jazzy/setup.bash).

    python3 scripts/extract_car_bag.py results/car/<run>/bag --out /tmp/<run>-signals.npz

Per topic: receive time (bag clock, s), header stamp (s) and the values used for timing checks:
imu (gyro x y z, accel x y z), pf (x, y, yaw), odom (speed, yaw rate, x, y, yaw), drive (speed, steering angle),
scan (nearest range).
"""

import argparse
import math

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

TOPICS = {"/ego_racecar/imu": "imu", "/ego_racecar/pf_odom": "pf", "/ego_racecar/wheel_odom": "odom", "/drive": "drive"}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.bag), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    classes = {t: get_message(types[t]) for t in TOPICS if t in types}
    rows = {name: [] for name in TOPICS.values()}
    while reader.has_next():
        topic, data, received = reader.read_next()
        msg = deserialize_message(data, classes[topic])
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        t = received * 1e-9
        name = TOPICS[topic]
        if name == "imu":
            g, a = msg.angular_velocity, msg.linear_acceleration
            rows[name].append((t, stamp, g.x, g.y, g.z, a.x, a.y, a.z))
        elif name == "pf":
            p = msg.pose.pose
            rows[name].append((t, stamp, p.position.x, p.position.y, yaw_of(p.orientation)))
        elif name == "odom":
            p = msg.pose.pose
            rows[name].append((t, stamp, msg.twist.twist.linear.x, msg.twist.twist.angular.z, p.position.x,
                               p.position.y, yaw_of(p.orientation)))
        elif name == "drive":
            rows[name].append((t, stamp, msg.drive.speed, msg.drive.steering_angle))
        elif name == "scan":
            ranges = np.asarray(msg.ranges)
            ranges = ranges[np.isfinite(ranges) & (ranges > 0.05)]
            rows[name].append((t, stamp, float(ranges.min()) if len(ranges) else np.nan))
    np.savez_compressed(args.out, **{k: np.asarray(v, np.float64) for k, v in rows.items() if v})
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    main()
