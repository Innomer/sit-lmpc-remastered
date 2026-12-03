import sys
import rosbag2_py
from rclpy.serialization import deserialize_message
from rcl_interfaces.msg import Log
r=rosbag2_py.SequentialReader();r.open(rosbag2_py.StorageOptions(uri=sys.argv[1]),rosbag2_py.ConverterOptions("",""));r.set_filter(rosbag2_py.StorageFilter(topics=["/rosout"]));seen={}
while r.has_next():
    _,d,_=r.read_next();m=deserialize_message(d,Log);k=(m.name,m.msg[:60]);seen[k]=seen.get(k,0)+1
for k,n in list(seen.items()):
    if any(w in (k[0]+k[1]).lower() for w in("pf","particle","range","local")):print(n,k)
