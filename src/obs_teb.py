import actionlib
from move_base_msgs.msg import MoveBaseGoal, MoveBaseAction
from geometry_msgs.msg import Quaternion, Twist
from pyquaternion import Quaternion as qt
import rospy
import torch
import time
import numpy as np
import os
import sys
from sensor_msgs.msg import LaserScan
td3_path = '/home/lwt/Reasearch1/td3'
sys.path.insert(0, td3_path)
os.path.abspath(os.path.join('/home/lwt/Reasearch1/td3', 'td3'))
from rl import TD3
from std_msgs.msg import Float32MultiArray
torch.manual_seed(666)
torch.cuda.manual_seed(666)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_printoptions(profile="full")
S_DIM = 3200
A_DIM = 4
min_state = 5
state = np.zeros((40, 80))
next_state = np.zeros((40, 80))
action = [0,0,0,0]
flag = True
publisher = rospy.Publisher('/move_base/TebLocalPlannerROS/action_topic', Float32MultiArray, queue_size=1)


def load_policy(policy, policy_path):
    policy.load(policy_path, "policy",340)
    policy.exploration_noise = 0
    return policy

policy = TD3(S_DIM, A_DIM)
policy = load_policy(policy, "/home/lwt/Reasearch1/Models/image_reward vel+done+arrive/")

# def scan_callback(scan_data):
#     global state,flag,min_state
#     state1 = np.array(scan_data.ranges[120:600]) 
#     state1 = np.where(np.isinf(state1), 5, state1)
#     state1 = np.where(np.isnan(state1), 5, state1)
#     min_state = state1.min()
#     image = np.zeros((40, 80))
#     angles = np.linspace(-1.57, 1.57, 480)

#     # 计算x和y的矢量化坐标
#     x_coords = state1 * np.cos(angles)
#     y_coords = state1 * np.sin(angles)

#     # 将坐标转换为图像坐标
#     img_x = ((2 - y_coords) / 0.05).astype(int)
#     img_y = (x_coords / 0.05).astype(int)

#     # 确保坐标在图像范围内并填充图像
#     valid_indices = (0 <= img_x) & (img_x < 80) & (0 <= img_y) & (img_y < 40)
#     image[img_y[valid_indices], img_x[valid_indices]] = 1
#     state = image
#     flag = True
def scan_callback(scan_data):
    global state,min_state
    
    state1 = np.array(scan_data.ranges[120:600]) 
    state1 = np.where(np.isinf(state1), 5, state1)
    state1 = np.where(np.isnan(state1), 5, state1)
    state1 [state1  > 2] = 5
    min_state = state1.min()
    # print("state1",state1)
    image = np.zeros((40, 80))
    angles = np.linspace(0, 3.14, 480)

    # # 计算x和y的矢量化坐标
    x_coords = state1 * np.cos(angles) + 2
    y_coords = state1 * np.sin(angles)
    img_x = ((x_coords) / 0.05).astype(int) 
    img_y = (y_coords / 0.05).astype(int)
    valid_indices = (0 <= img_x) & (img_x < 80) & (0 <= img_y) & (img_y < 40)
    
    image[39-img_y[valid_indices], img_x[valid_indices]] = 1
    state = image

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
        self.nav_as = actionlib.SimpleActionClient(
            '/move_base', MoveBaseAction)
        self.global_goal = _create_global_goal(self.goal[0], self.goal[1])
       
    def set_global_goal(self):
        self.nav_as.wait_for_server()
        try:
            self.nav_as.send_goal(self.global_goal)
            # print("Published globe goal position!")
        except (rospy.ServiceException) as e:
            print("/move_base service call failed")
    

def main():
    rospy.init_node("set_goal", anonymous=True)
    global state, next_state, flag, min_state,action
    agent = Agent()
    agent.set_global_goal()  
    rospy.Subscriber("/front/scan", LaserScan, scan_callback)

    while not rospy.is_shutdown():
        action = policy.select_action(state).reshape(-1).tolist()    
        formatted_action_str = [f"{a:.2f}" for a in action]
        print("Formatted action as strings:", formatted_action_str)

        action_msg = Float32MultiArray()
        action_msg.data = action
        publisher.publish(action_msg)
        time.sleep(0.1)  # 控制循环频率
            
            

if __name__ == '__main__':
    main()
