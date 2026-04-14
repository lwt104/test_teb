import actionlib
from move_base_msgs.msg import MoveBaseGoal, MoveBaseAction
from geometry_msgs.msg import Quaternion, Twist, PoseWithCovarianceStamped
from nav_msgs.msg import Path,OccupancyGrid
from pyquaternion import Quaternion as qt
from gazebo_msgs.srv import SetModelState, GetModelState
from gazebo_simulation import GazeboSimulation
import rospy
import argparse
import numpy as np


def get_model_state():
  rospy.wait_for_service("/gazebo/get_model_state")
  try:
      return _model_state('jackal', 'map')
  except (rospy.ServiceException):
      rospy.logwarn("/gazebo/get_model_state service call failed")  
      
def _create_global_goal(x, y):
    """
    Create a MoveBaseGoal with x, y position and yaw rotation (in degrees).
    Returns a MoveBaseGoal
    """
    mb_goal = MoveBaseGoal()
    mb_goal.target_pose.header.frame_id = 'map'  # Note: the frame_id must be map
    mb_goal.target_pose.pose.position.x = y
    mb_goal.target_pose.pose.position.y = x
    # z must be 0.0 (no height in the map)
    mb_goal.target_pose.pose.position.z = 0

    e = qt(axis=[0, 0, 1], angle=0).elements
    mb_goal.target_pose.pose.orientation = Quaternion(e[1], e[2], e[3], e[0])

    return mb_goal

class Agent(object):
    def __init__(self):
        # Goal position 目标位置
        self.goal = [0.0, 10.0]
        self.flag=0
        self.msg2 = Twist()
        self.vel_x_limit = 2
        self.vel_ang_limit = 4
        # 任务状态
        self.vel_pub=rospy.Publisher('/limit_cmd_vel', Twist, queue_size=1)
        self.nav_as = actionlib.SimpleActionClient(
            '/move_base', MoveBaseAction)
        self.global_goal = _create_global_goal(self.goal[0], self.goal[1])
        self.limit_vel = rospy.Subscriber(
            "/movebase_cmd_vel", Twist, self.limit_vel,queue_size=1)
       
    def set_global_goal(self):
        self.nav_as.wait_for_server()
        try:
            self.nav_as.send_goal(self.global_goal)
            print("Published globe goal position!")
        except (rospy.ServiceException) as e:
            print("/move_base service call failed")
    def limit_vel(self, msg):
        
        last_vx=self.msg2.linear.x
        last_omega=self.msg2.angular.z
        
        self.msg2=msg
        
        vx = msg.linear.x
        omega = msg.angular.z
        if vx>self.vel_x_limit:
            vx=self.vel_x_limit
        if vx<-self.vel_x_limit:
            vx=-self.vel_x_limit
            
        if abs(vx-last_vx)>0.05*1.5:
            vx=last_vx+np.sign(vx-last_vx)*0.05*1.5
        
        if omega>self.vel_ang_limit:
            omega=self.vel_ang_limit
        if omega<-self.vel_ang_limit:
            omega=-self.vel_ang_limit   
            
        if abs(omega-last_omega)>0.05*15:
            omega=last_omega+np.sign(omega-last_omega)*0.05*15 
            
        self.msg2.linear.x=vx
        self.msg2.angular.z=omega
            
        self.vel_pub.publish(self.msg2)
        
def setgoal():
    rospy.init_node("set_goal", anonymous=True)
    agent = Agent()
    agent.set_global_goal()
    while not rospy.is_shutdown():
        a = 1
if __name__ == '__main__': 
    
    try:
        setgoal()
    except rospy.ROSInterruptException:
        pass