import rospy
import numpy as np
import math 
from std_srvs.srv import Empty
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState, GetModelState, DeleteModel, SpawnModel, SpawnModelRequest,SetModelStateRequest
from geometry_msgs.msg import Quaternion
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from geometry_msgs.msg import Pose
# import tf.transformations
import time
from tqdm import tqdm
from geometry_msgs.msg import Quaternion as GeoQuaternion
def create_quaternion_from_yaw(yaw):
    """ 通过绕 z 轴的旋转角度 yaw 来计算四元数 """
    half_yaw = yaw / 2.0
    return GeoQuaternion(
        x=0.0,
        y=0.0,
        z=math.sin(half_yaw),
        w=math.cos(half_yaw)
    )
def create_model_state(x, y, z, angle):
    model_state = ModelState()
    model_state.model_name = 'jackal'
    model_state.pose.position.x = x
    model_state.pose.position.y = y
    model_state.pose.position.z = z
    # e = Quaternion(axis = [0, 0, 1], angle = angle).elements
    # model_state.pose.orientation = GeoQuaternion(e[1], e[2], e[3], e[0])
    
    model_state.pose.orientation = create_quaternion_from_yaw(angle)
    model_state.reference_frame = "map"  #world
    
    return model_state


class GazeboSimulation():

    def __init__(self, init_position = [0, 0, 0]):
        self._pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self._unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self._reset = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
        self._model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
        self._reset_proxy = rospy.ServiceProxy('gazebo/reset_world', Empty)
        self.remove_model = rospy.ServiceProxy('/gazebo/delete_model',DeleteModel)
        self.spawn_model = rospy.ServiceProxy('gazebo/spawn_sdf_model',SpawnModel)
        self.timer = rospy.Timer(rospy.Duration(0.05), self.timer_callback)


        self._init_model_state = create_model_state(init_position[0],init_position[1],0,init_position[2])
        
        self.collision_count = 0
        self._collision_sub = rospy.Subscriber("/collision", Bool, self.collision_monitor)
        self.now_world_id = 0
        
    def timer_callback(self, event):
        self.get_model_state()
    def collision_monitor(self, msg):
        if msg.data:
            self.collision_count += 1
    
    def get_hard_collision(self):
        # hard collision count since last call
        collided = self.collision_count > 0
        self.collision_count = 0
        return collided

    def pause(self):
        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            self._pause()
        except rospy.ServiceException:
            print ("/gazebo/pause_physics service call failed")

    def unpause(self):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self._unpause()
        except rospy.ServiceException:
            print ("/gazebo/unpause_physics service call failed")

    def reset(self):
        """
        /gazebo/reset_world or /gazebo/reset_simulation will
        destroy the world setting, here we used set model state
        to put the model back to the origin
        """
        # rospy.wait_for_service("/gazebo/set_model_state")
        rospy.wait_for_service("/gazebo/set_model_state")
        try:
            # reset_x=-2
            # reset_y=3
            reset_x=-2
            reset_y=4
            self._reset(create_model_state(reset_x,reset_y,0,1.57))
            print("Reset ===================================>  " ,"X",reset_x,"Y",reset_y)
        except (rospy.ServiceException):
            rospy.logwarn("/gazebo/set_model_state service call failed")

    def get_laser_scan(self):
        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('front/scan', LaserScan, timeout=5)
            except:
                pass
        return data

    def get_model_state(self):
        rospy.wait_for_service("/gazebo/get_model_state")
        try:
            return self._model_state('jackal', 'world')
        except (rospy.ServiceException):
            rospy.logwarn("/gazebo/get_model_state service call failed")

    def reset_init_model_state(self, init_position = [0, 0, 0]):
        """Overwrite the initial model state
        Args:
            init_position (list, optional): initial model state in x, y, z. Defaults to [0, 0, 0].
        """
        self._init_model_state = create_model_state(init_position[0],init_position[1],0,init_position[2])
        
    def change_world(self, world_id):
        
        self.pause()
        time.sleep(0.05)
        
        f=open('/home/lwt/jackal_ws/src/jackal_helper/worlds/world_txt/'+str(world_id)+'.txt',"r")
        # f=open('/home/lwt/jackal_ws/src/jackal_helper/worlds/new_world/'+str(world_id)+'.txt',"r")
        count=0
        t1=time.time()
        for k in f:
            x,y=k[:-1].split(",")
            x,y=eval(x),eval(y)
            
            model_state = ModelState()
            model_state.model_name = str(count)
            model_state.pose.position.x = x
            model_state.pose.position.y = y
            model_state.pose.position.z = 0
            model_state.reference_frame = "world"
            rospy.wait_for_service("/gazebo/set_model_state")
            self._reset(model_state)
            count+=1
            
        for ccount in range(count,400):
            model_state = ModelState()
            model_state.model_name = str(ccount)
            model_state.pose.position.x = -ccount*0.15
            model_state.pose.position.y = -1
            model_state.pose.position.z = 0
            model_state.reference_frame = "world"
            rospy.wait_for_service("/gazebo/set_model_state")
            self._reset(model_state)

        t2=time.time()
        print("Reset Time:",t2-t1)
        
        self.unpause()
        time.sleep(0.05)
        
        
    def initial(self):
        for i in tqdm(range(400)):#400

            initial_pose=Pose()
            initial_pose.position.x=30-0.15*i
            initial_pose.position.y=0
            initial_pose.position.z=0

            # f=open('/home/lwt/IMAPP/sdf/'+str(i)+'.sdf','r')
            f=open('/home/lwt/jackal_ws/src/jackal_helper/worlds/one.sdf','r')
            sdff=f.read()
            f.close()

            rospy.wait_for_service('gazebo/spawn_sdf_model')
            t1=time.time()

            self.spawn_model(str(i),sdff,"namespace",initial_pose,"world")
            t2=time.time()
            # print("Spawn Time:", t2-t1, "s")
            time.sleep(0.01)
       
                
            
    def create_world(self,world_id):
        self.pause()
        time.sleep(0.5)
        f=open('/home/lwt/jackal_ws/src/jackal_helper/worlds/world_txt/'+str(world_id)+'.txt',"r")
        # f=open('/home/lwt/jackal_ws/src/jackal_helper/worlds/new_world/'+str(world_id)+'.txt',"r")
        count=0
        t1=time.time()
        for k in f:
            x,y=k[:-1].split(",")
            x,y=eval(x),eval(y)
            
            model_state = ModelState()
            model_state.model_name = str(count)
            model_state.pose.position.x = x
            model_state.pose.position.y = y
            model_state.pose.position.z = 0
            model_state.reference_frame = "world"
            rospy.wait_for_service("/gazebo/set_model_state")
            self._reset(model_state)
            count+=1
            
            
        for ccount in range(count,400):
            model_state = ModelState()
            model_state.model_name = str(ccount)
            model_state.pose.position.x = -ccount*0.15
            model_state.pose.position.y = -1
            model_state.pose.position.z = 0
            model_state.reference_frame = "world"
            rospy.wait_for_service("/gazebo/set_model_state")
            self._reset(model_state)

        t2=time.time()
        print("Reset Time:",t2-t1)
            
        self.unpause()
        time.sleep(0.05)
        