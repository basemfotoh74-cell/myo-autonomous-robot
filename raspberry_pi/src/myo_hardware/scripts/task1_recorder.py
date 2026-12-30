import time,rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped,TwistStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
rclpy.init();n=Node('myo_recorder');f=open(time.strftime('/myo_reference/wheel_%H%M%S.csv'),'w',buffering=1);t0=time.monotonic()
w=lambda k,*v:f.write('%.3f,%s,%s\n'%(time.monotonic()-t0,k,','.join('%.4f'%x for x in v)))
n.create_subscription(Vector3Stamped,'/hardware/wheel_pwm',lambda m:w('pwm',m.vector.x,m.vector.y,m.vector.z),10)
n.create_subscription(Vector3Stamped,'/hardware/wheel_targets',lambda m:w('target',m.vector.x,m.vector.y,m.vector.z),10)
def od(m):
    v,o=m.twist.twist.linear.x,m.twist.twist.angular.z; w('wheel',v-o*.1757,v+o*.1757,m.pose.pose.position.x)
n.create_subscription(Odometry,'/diff_drive_base_controller/odom',od,10)
n.create_subscription(TwistStamped,'/diff_drive_base_controller/cmd_vel',lambda m:w('cmd',m.twist.linear.x,m.twist.angular.z),10)
n.create_subscription(Bool,'/hardware/drive_enabled',lambda m:w('armed',float(m.data)),10)
while time.monotonic()-t0<1800: rclpy.spin_once(n,timeout_sec=.2)
