#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import rospy
import numpy as np
import random
import time
import torch
from robot_localization.srv import SetPose
import torch.nn as nn
from actionlib_msgs.msg import GoalStatusArray
import dynamic_reconfigure.client
from ptdrl_vae import VAE
from geometry_msgs.msg import Quaternion, Twist, PoseWithCovarianceStamped
from std_srvs.srv import Empty
from gazebo_msgs.srv import SpawnModel, DeleteModel
from torchvision.transforms import InterpolationMode
from gazebo_msgs.msg import ModelState
from sensor_msgs.msg import LaserScan
import agent
from learning.model import  Discriminator
import rospkg
import math
import subprocess
from os.path import join
from gazebo_simulation import GazeboSimulation

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def create_PoseWithCovarianceStamped():
        """
        Create initial pose in odometery frame (used to reset)
        """
        a = PoseWithCovarianceStamped()
        a.header.frame_id = 'odom'#odom
        a.pose.pose.position.x = 0.0
        a.pose.pose.position.y = 0.0
        a.pose.pose.position.z = 0.0
        a.pose.pose.orientation.x = 0.0
        a.pose.pose.orientation.y = 0.0
        a.pose.pose.orientation.z = 0.0
        a.pose.pose.orientation.w = 1.0#0
        return a

class Env():
    def __init__(self, is_training, param_name, param_init, delta_range_dict, range_dict, reward_args):
        self.state = np.zeros((20, 40))
        self.last_goal_distance = math.hypot(10 - 0, 0 - 0)
        self.final_goal_distance = math.hypot(0, 0 - 0)
        # set config
        self.param_name = param_name
        self.param_init = param_init
        self.range_dict = range_dict
        self.delta_range_dict = delta_range_dict

        self.paradict = {}

        for init, pn in zip(self.param_init, self.param_name):
            self.paradict[pn] = init

        self.step_time = 1

        self.step_reward = reward_args["step_reward"]
        self.collision = reward_args["collision"]
        self.goal_distance_reward = reward_args["goal_distance_reward"]
        self.stuck_punishment = reward_args["stuck_punishment"]
        self.punishment_reward = reward_args["punishment_reward"]
        self.reward_scale = reward_args["reward_scale"]
        self.success_reward = reward_args["success_reward"]
        self.global_path_dist_punishment = reward_args["global_path_dist_punishment"]
        
        # Simulation 仿真设置
        self.reset_proxy = rospy.ServiceProxy('gazebo/reset_simulation', Empty)
        self.unpause_proxy = rospy.ServiceProxy(
            'gazebo/unpause_physics', Empty)
        self.pause_proxy = rospy.ServiceProxy('gazebo/pause_physics', Empty)
       
        self.goal_model = rospy.ServiceProxy(
            '/gazebo/spawn_sdf_model', SpawnModel)
        self.del_model = rospy.ServiceProxy(
            '/gazebo/delete_model', DeleteModel)

        self.pub = rospy.Publisher(
            '/gazebo/set_model_state', ModelState, queue_size=1)
        self._reset_odom = rospy.ServiceProxy('/set_pose', SetPose)
        rospy.Subscriber("/front/scan", LaserScan, self.scan_callback, queue_size=1)
        rospack = rospkg.RosPack()
        base_path = rospack.get_path('jackal_helper')

        self.gmapping_launch = join(base_path, 'launch', 'gmapping.launch')
       
        self.launch_gmapping()
      
        
       
        self.init_position = [-2, 4, 1.57]
        self.goal_position = [-2, 14, 1.57]
        self.done_collision = False
        self.done_reached_goal = False
        self.gazebo_sim = GazeboSimulation(init_position=self.init_position)
        self.gazebo_sim.reset()
        self.agent = agent.Agent()
        rospy.set_param('/use_sim_time', True)

        self._seed()
        self.reset()
        
        
        
    def launch_gmapping(self):
        self.gmapping_process = subprocess.Popen([
            'roslaunch',
            self.gmapping_launch
        ])
        
        
    def shutdown_gmapping(self):
        self.gmapping_process.terminate()
    

    def scan_callback(self,scan_data):

        state1 = np.array(scan_data.ranges[120:600]) 
        state1 = np.where(np.isinf(state1), 5, state1)
        state1 = np.where(np.isnan(state1), 5, state1)
        state1 [state1  > 2] = 5
        min_state = np.mean(sorted(state1)[:10])
        # print("state1",state1)
        image = np.zeros((20, 40))
        angles = np.linspace(0, 3.14, 480)

        # # 计算x和y的矢量化坐标
        x_coords = state1 * np.cos(angles) + 2
        y_coords = state1 * np.sin(angles)
        img_x = ((x_coords) / 0.1).astype(int) 
        img_y = (y_coords / 0.1).astype(int)
        valid_indices = (0 <= img_x) & (img_x < 40) & (0 <= img_y) & (img_y < 20)
        
        image[19-img_y[valid_indices], img_x[valid_indices]] = 1
        self.state = image
        
    
    def change_velocity_limit(self, vx, omega):
        self.agent.robot_config.vel_x_limit=vx
        self.agent.robot_config.vel_ang_limit=omega
        

    def _seed(self, seed=None):
        torch.manual_seed(666)
        np.random.seed(666)
        torch.cuda.manual_seed(666)
        random.seed(666)

    def update_parma(self,action):
        for param_value, param_name in zip(action, self.param_name):

            delta = self.range_dict[param_name][1] - \
                self.range_dict[param_name][0]

            param_value = (param_value+1.)/2.  # [0,1]

            param_value = self.range_dict[param_name][0] + \
                param_value*delta

            self.paradict[param_name] = param_value
            
            if self.paradict[param_name] > self.range_dict[param_name][1]:
                self.paradict[param_name] = self.range_dict[param_name][1]
            elif self.paradict[param_name] < self.range_dict[param_name][0]:
                self.paradict[param_name] = self.range_dict[param_name][0]
                
            self.paradict[param_name] = round(self.paradict[param_name], 2)
   
        print("self.paradict2",self.paradict)
        a = self.paradict.copy()

        self.client.update_configuration(self.paradict)
        return a
     
        
    # env step
    def step(self):
        # x,y = self.agent.robot_config.get_robot_status()
        x = self.gazebo_sim.get_model_state().pose.position.y - 4
        y = self.gazebo_sim.get_model_state().pose.position.x + 2
        state, done, arrive = self._observation_builder(x)
        self.final_goal_distance = math.hypot(10 - x, 0 - y)
        reward = self.last_goal_distance - self.final_goal_distance# + self.agent.robot_config.vel - 1
        self.last_goal_distance = self.final_goal_distance
        # print(self.agent.robot_config.vel,"velllllll")
        if done:
            reward -= 10
        if arrive:
            reward += 10
        state=np.array(state)

        return state, reward, done, arrive
        
    def _observation_builder(self,x1):
        
        
        # np.concatenate(self.state, self.agent.robot_config.vel)
      
        self.done_collision = False

        if self.gazebo_sim.get_hard_collision():
            self.done_collision = True

        if x1 > 9:
            self.done_reached_goal = True
        else:
            self.done_reached_goal = False
        print("self.agent.robot_config.X",x1)
        return self.state, self.done_collision, self.done_reached_goal
    
    
    
    def reset_robot_in_odom(self):
        rospy.wait_for_service('/set_pose')
        try:
            self._reset_odom(create_PoseWithCovarianceStamped())
        except rospy.ServiceException:
            print("/set_pose service call failed")
    
    def reset(self):
        self.last_goal_distance = math.hypot(10 - 0, 0 - 0)
        self.final_goal_distance = math.hypot(0, 0 - 0)
        self.gazebo_sim.unpause()
        self.agent.cancel_goal()
        self.gazebo_sim.reset()
        self.agent.reset_robot_in_odom()
  
        rospy.sleep(1.0)
        self.gazebo_sim.reset()
        
        self.agent.reset_robot_in_odom()
        self.agent._clear_costmap()
         
        # self.shutdown_gmapping()
        os.system("killall -9 gmapping")
        
        rospy.sleep(1)
        self.launch_gmapping()
        self.paradict = {}
        time.sleep(1)
        for init, pn in zip(self.param_init, self.param_name):
            self.paradict[pn] = init


        self.agent.set_global_goal()
        time.sleep(0.1)
        self.client = dynamic_reconfigure.client.Client(
            'move_base/TebLocalPlannerROS')
        self.client.update_configuration(self.paradict)

      

        print("=============================>  Env Reset <=============================")

        return self.state


if __name__ == '__main__':
    rospy.init_node('model_based_policy_gradient', log_level=rospy.WARN)
    env = Env(True)