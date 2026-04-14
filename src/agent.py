# -*- coding: utf-8 -*-

# 单个机器人控制函数
import math
from gazebo_msgs.msg import ModelStates
import rospy
from scipy import interpolate
from geometry_msgs.msg import Quaternion, Twist, PoseWithCovarianceStamped
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from actionlib_msgs.msg import GoalStatusArray
from move_base_msgs.msg import MoveBaseGoal, MoveBaseAction
from sensor_msgs.msg import LaserScan
from PIL import Image
import torch
import torch.nn as nn
from robot_localization.srv import SetPose
from gazebo_msgs.srv import SetModelState, GetModelState
from std_srvs.srv import Empty
from ptdrl_vae import VAE
import numpy as np
import actionlib
from pyquaternion import Quaternion as qt
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
vae = VAE(1, 32).to(device)
checkpoint = torch.load('/home/lwt/CNN-VAE/saved_models/model_ptdrl/Models/1900.pt')
vae.load_state_dict(checkpoint['model_state_dict'])  

def transform_lg(wp, X, Y, PSI):
    R_r2i = np.matrix([[np.cos(PSI), -np.sin(PSI), X],
                      [np.sin(PSI), np.cos(PSI), Y], [0, 0, 1]])
    R_i2r = np.linalg.inv(R_r2i)
    pi = np.matrix([[wp[0]], [wp[1]], [1]])
    pr = np.matmul(R_i2r, pi)
    lg = np.array([pr[0, 0], pr[1, 0]])
    return lg


def transform_gp(gp, X, Y, PSI):
    R_r2i = np.matrix([[np.cos(PSI), -np.sin(PSI), X],
                      [np.sin(PSI), np.cos(PSI), Y], [0, 0, 1]])
    R_i2r = np.linalg.inv(R_r2i)

    pi = np.concatenate([gp, np.ones_like(gp[:, :1])], axis=-1)
    pr = np.matmul(R_i2r, pi.T)
    return np.asarray(pr[:2, :])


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


class Robot_config():
    def __init__(self):
        self.X = 0  # inertia frame
        self.Y = 0
        self.Z = 0
        self.PSI = 0
        self.global_path = np.zeros([25, 2])
        self.global_path_Path= Path()
        self.local_path=np.zeros([11, 2])   
        self.local_path_Path= Path()
        self.gx = 0  # body frame
        self.gy = 0
        self.gp = 0
        self.scan = []
        self.posex=0
        self.positions = [0,0]
        self.posy=0
        self.los = 1
        self.bad_vel = 0
        self.vel_counter = 0
        self.vel = 0
        self.odom = Odometry()
        self.odometry=0
        self.costmap=np.zeros([1, 32])
        self.vel_x_limit = 2
        self.vel_ang_limit = 4
        self.vel_pub=rospy.Publisher('/limit_cmd_vel', Twist, queue_size=1)
        self.msg2=Twist()
        self.flag_pose = False
        self.flag = True
        self._model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)

    def model_states_callback(self,msg):
        if (self.flag_pose and 'jackal' in msg.name):
            index = msg.name.index('jackal')
           
            self.positions = [round(msg.pose[index].position.x +2 ,2),round(msg.pose[index].position.y - 3,2)]
    # def get_robot_status(self, msg):
    #     self.odom = msg
    #     q1 = msg.pose.pose.orientation.x
    #     q2 = msg.pose.pose.orientation.y
    #     q3 = msg.pose.pose.orientation.z
    #     q0 = msg.pose.pose.orientation.w
    #     self.X = msg.pose.pose.position.x
    #     self.Y = msg.pose.pose.position.y
    #     self.Z = msg.pose.pose.position.z
    #     self.PSI = np.arctan2(2 * (q0*q3 + q1*q2), (1 - 2*(q2**2+q3**2)))
        
    def get_robot_status(self):
        rospy.wait_for_service('/gazebo/get_model_state')
        try:
            get_model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
            response = get_model_state("jackal", 'world')
            position = response.pose.position
            self.X = position.x + 2
            self.Y = position.y - 4
            return self.X,self.Y
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
            return 0, 0
           

    def get_scan(self,msg):
        modified_scan = LaserScan()
        modified_scan = msg # 复制所有原始数据
        modified_scan.ranges = list(msg.ranges)
        
        # 将所有超过4米的距离值设置为4米，并保存到self.scan
        for i in range(len(modified_scan.ranges)):
            if modified_scan.ranges[i] > 4.0:
                modified_scan.ranges[i] = 4.0
        
        # 更新类实例属性
        self.scan = modified_scan.ranges
        
        
    def get_global_path(self,msg): 
        self.global_path_Path=msg
        
    def get_model_state(self):
        rospy.wait_for_service("/gazebo/get_model_state")
        try:
            return self._model_state('jackal', 'world')
        except (rospy.ServiceException):
            rospy.logwarn("/gazebo/get_model_state service call failed")
            
    def callback_odom(self,msg):
        self.odometry=math.sqrt((msg.pose.pose.position.x)**2+(msg.pose.pose.position.y)**2)
        
            
    def get_local_path(self,msg):

        x_n_t,y_n_t=[],[]
        tc=[]
        gpx_n_t,gpy_n_t,t_n_t=[],[],[]
        x,y,t,realt=[],[],[],[]
        gpx,gpy,gpt=[],[],[]
        gpi=0
        k=0
        locali=0
        # _model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
        # pos = self._model_state('jackal', 'map').pose
        rospy.wait_for_service("/gazebo/get_model_state")
        pos=self._model_state('jackal', 'map').pose
        pos.position.x+=2
        pos.position.y-=3
        posx=pos.position.y
        posy=-pos.position.x
        self.X = posx
        self.Y = posy
        # print("posx:",posx)
        # print("posy:",posy)
        
        for pose in self.global_path_Path.poses:
            if 0<(pose.pose.position.x-posx)<1.5 and abs(pose.pose.position.y-posy)<1.5:  
                gpx.append(pose.pose.position.x-posx)
                gpy.append(pose.pose.position.y-posy)
                gpt.append(gpi)
                gpi+=1 
        if len(gpt)>30:
            try:
                gpxck = interpolate.splrep(gpt, gpx)
                gpyck = interpolate.splrep(gpt, gpy)
                for j in range(1,31):
                    gpx_n_t.append(interpolate.splev((len(gpt)/30)*j, gpxck, der=0)) 
                    gpy_n_t.append(interpolate.splev((len(gpt)/30)*j, gpyck, der=0))
                gpx_n_t=np.array(gpx_n_t)
                gpy_n_t=np.array(gpy_n_t)
                gphat = np.column_stack((gpx_n_t[:25], gpy_n_t[:25]))#.tolist()
                self.global_path = np.round(gphat,2)
            except:
                gpx_n_t=gpx[1]
                gpy_n_t=gpy[1] 
                print("error1")   
        else :  
                self.global_path=np.zeros([25, 2])       
        t_init = 0
        point_init = 0
        # for point in msg.poses:
        #     if (point.pose.position.x-posx)<0:
        #         t_init = point.header.stamp.nsecs/ 1e3
        #         point_init = point.pose.position.x
        #     if (0<(point.pose.position.x-posx)<1.5 and abs(point.pose.position.y-posy)<1.5):
            
        #         tc.append(t_init + (point.header.stamp.nsecs/ 1e3 - t_init) * ((posx - point_init) / (point.pose.position.x - point_init + 0.0001)))
        #         x.append(point.pose.position.x-posx)
        #         y.append(point.pose.position.y-posy)
        #         traj_t = point.header.stamp.nsecs/ 1e3 - tc[0]
        #         realt.append(traj_t)
        t_init = msg.poses[0].header.stamp.nsecs/ 1e3
        point_init = msg.poses[0].pose.position.x
        for point in msg.poses:
            tc.append(t_init + (point.header.stamp.nsecs/ 1e3 - t_init) * ((posx - point_init) / (point.pose.position.x - point_init + 0.0001)))
            x.append(point.pose.position.x-posx)
            y.append(point.pose.position.y-posy)
            traj_t = point.header.stamp.nsecs/ 1e3 - tc[0]
            realt.append(traj_t)
               
        if(len(x)>0):
            try:
                x_coeffs = np.polyfit(realt, x, deg=1)  # 这里使用二次多项式拟合
                x_poly = np.poly1d(x_coeffs)

                # 拟合y和t的多项式
                y_coeffs = np.polyfit(realt, y, deg=1)  # 同样使用二次多项式拟合
                y_poly = np.poly1d(y_coeffs)

                # 生成新的时间点（每隔0.1秒，只取前十个值）
                new_t = np.linspace(0.1, 1.0, 10)

                # 计算这些时间点对应的x和y值
                new_x = x_poly(new_t)
                new_y = np.array(y_poly(new_t))
                new_x = np.insert(new_x, 0, 0)
                new_y = np.insert(new_y, 0, 0)
                dataset = np.column_stack((new_x, new_y))
                self.local_path = np.round(dataset,2)
            except:
                self.local_path=np.zeros([11, 2])  
                print("error_poly",x)
        else: 
            self.local_path=np.zeros([11, 2])   
            print("x<0")

    

    def vel_monitor(self, msg):
        """
        Count the number of velocity command and velocity command
        that is smaller than 0.2 m/s (hard coded here, count as self.bad_vel)
        """
        vx = msg.linear.x
        if vx <= 0.2:
            self.bad_vel += 1
        self.vel_counter += 1
        self.vel = vx
        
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

        
    def callback_costmap(self, msg):
        
        self.flag = True
        
        map=np.array(msg.data).reshape([100,100])
        image = Image.fromarray(np.uint8(map))
        image_transforms = [
                transforms.Resize((64, 64),InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ] 
        image_transforms = transforms.Compose(image_transforms)
        img = image_transforms(image).unsqueeze(0).to(device)
        recon_batch, mu, logvar = vae(img)
        mu = mu.view(1,-1).cpu().detach()
        self.costmap=mu
        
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


class Agent(object):
    def __init__(self):
        # Goal position 目标位置
        # self._model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
        # self.real_pose = self._model_state('jackal', 'map').pose
        self.goal = [0.0, 10.0]
        self.flag=0
        # 任务状态
        self.done_collision = False
        self.done_reached_goal = False
        self.move_base_status_sub = rospy.Subscriber('/move_base/status', GoalStatusArray, self.status_callback, queue_size=10)
        # Publisher & Subscriber
        self.nav_as = actionlib.SimpleActionClient(
            '/move_base', MoveBaseAction)
        self.global_goal = _create_global_goal(self.goal[0], self.goal[1])
        self._reset_odom = rospy.ServiceProxy('/set_pose', SetPose)
        self._clear_costmap = rospy.ServiceProxy(
            '/move_base/clear_costmaps', Empty)

        self.robot_config = Robot_config()
        # self.sub_robot = rospy.Subscriber(
        #     "/odometry/filtered", Odometry, self.robot_config.get_robot_status,queue_size=1)
        self.sub_scan = rospy.Subscriber(
            "/front/scan", LaserScan, self.robot_config.get_scan,queue_size=1)
        self.sub_local = rospy.Subscriber(
            "/move_base/TebLocalPlannerROS/local_plan", Path, self.robot_config.get_local_path,queue_size=1)
        self.sub_gp = rospy.Subscriber(
            "/move_base/TebLocalPlannerROS/global_plan", Path, self.robot_config.get_global_path,queue_size=1)
        rospy.Subscriber("/gazebo/model_states", ModelStates, self.robot_config.model_states_callback,queue_size=1)
        self.sub_vel = rospy.Subscriber(
            "/jackal_velocity_controller/cmd_vel", Twist, self.robot_config.vel_monitor,queue_size=1)
        
        # self.limit_vel = rospy.Subscriber(
        #     "/move_base/teb_cmd_vel", Twist, self.robot_config.limit_vel,queue_size=10)
        # self.limit_vel = rospy.Subscriber(
        #     "/movebase_cmd_vel", Twist, self.robot_config.limit_vel,queue_size=10)
        self.sub_costmap = rospy.Subscriber(
            '/move_base/local_costmap/costmap', OccupancyGrid, self.robot_config.callback_costmap, queue_size=10)
        self.sub_odom=rospy.Subscriber('/jackal_velocity_controller/odom',Odometry,self.robot_config.callback_odom, queue_size=10)
        
    def set_global_goal(self):
        self.nav_as.wait_for_server()
        try:
            self.nav_as.send_goal(self.global_goal)
        except (rospy.ServiceException) as e:
            print("/move_base service call failed")
    
    def status_callback(self, status_array):
        if status_array.status_list:
            goal_status = status_array.status_list[-1].status  
            if goal_status == 3:  
                self.flag=1       
    
    def cancel_goal(self):
        self.nav_as.wait_for_server()
        try:
            self.nav_as.cancel_all_goals()
            # print("Published globe goal position!")
        except (rospy.ServiceException) as e:
            print("/move_base service call failed")
    

    def reset_robot_in_odom(self):
        rospy.wait_for_service('/set_pose')
        try:
            self._reset_odom(create_PoseWithCovarianceStamped())
        except rospy.ServiceException:
            print("/set_pose service call failed")

    def clear_costmap(self):
        rospy.wait_for_service('/move_base/clear_costmaps')
        try:
            self._clear_costmap()
        except rospy.ServiceException:
            print("/clear_costmaps service call failed")

    def get_global_dist(self):
        gp = self.robot_config.global_path
        X = self.robot_config.X
        Y = self.robot_config.Y
        min_dist = 100

        if len(gp) > 0:
            for wp in gp:
                dist = (np.array(wp)-np.array([X, Y]))**2
                dist = np.sum(dist, axis=0)
                dist = np.sqrt(dist)
                if dist < min_dist:
                    min_dist = dist
        if min_dist==100:
            min_dist=0
        return min_dist

