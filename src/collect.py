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
from scipy import interpolate
import cv2



costmap=np.zeros([100,100])
dataset=[]
global_path = []
local_path=[]
gp_count = 0

def get_global_path(msg): 
    global global_path
    global_path=msg
    
def callback_costmap(msg):
    global costmap
    map=msg.data
    map=np.array(map).reshape([100,100])
    costmap=map

def get_local_path(msg):
    global global_path
    global local_path
    global gp_count
    global dataset
    global costmap
    
    x_n_t,y_n_t=[],[]
    tc=[]
    gpx_n_t,gpy_n_t,t_n_t=[],[],[]
    x,y,t,realt=[],[],[],[]
    gpx,gpy,gpt=[],[],[]
    gpi=0
    k=0
    time_interval = 0.1
    locali=0
    _model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
    real_pose = _model_state('jackal', 'map').pose
    pos = real_pose
    pos.position.x+=2
    pos.position.y-=3
    posx=pos.position.y
    posy=-pos.position.x
    
    print("posx:",posx)
    print("posy:",posy)
    if(global_path != []):
        for pose in global_path.poses:
            if 0<(pose.pose.position.x-posx)<1.5 and abs(pose.pose.position.y-posy)<1.5:  
                gpx.append(pose.pose.position.x-posx)
                gpy.append(pose.pose.position.y-posy)
                gpt.append(gpi)
                gpi+=1 
        if len(gpt)>0:
            try:
                  gpxck = interpolate.splrep(gpt, gpx)
                  gpyck = interpolate.splrep(gpt, gpy)
                  for j in range(1,31):
                      gpx_n_t.append(interpolate.splev((len(gpt)/30)*j, gpxck, der=0)) 
                      gpy_n_t.append(interpolate.splev((len(gpt)/30)*j, gpyck, der=0))
                  gpx_n_t=np.array(gpx_n_t)
                  gpy_n_t=np.array(gpy_n_t)
                  gphat = np.column_stack((gpx_n_t[:25], gpy_n_t[:25]))#.tolist()
                  gphat = np.round(gphat,2)
            except:
                gpx_n_t=gpx[1]
                gpy_n_t=gpy[1] 
                print("error1")          
    
        for point in msg.poses:
            if (point.pose.position.x-posx)<0:
                t_init = point.header.stamp.nsecs/ 1e3
                point_init = point.pose.position.x
            if (0<(point.pose.position.x-posx)<1.5 and abs(point.pose.position.y-posy)<1.5):
                tc.append(t_init + (point.header.stamp.nsecs/ 1e3 - t_init) * ((posx - point_init) / (point.pose.position.x - point_init)))
                x.append(point.pose.position.x-posx)
                y.append(point.pose.position.y-posy)
                traj_t = point.header.stamp.nsecs/ 1e3 - tc[0]
                realt.append(traj_t)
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
                print("aaaaaaaaaaa",new_x)
                dataset = np.column_stack((new_x, new_y))
                dataset = np.round(dataset,2)
                k+=1
        k=0  
        if  len(gpx)>30:
            costmap_now=costmap
            costmap_now=costmap_now[:,::-1]
            # cv2.imwrite('/home/lwt/data_teb_time/costmap/'+str(gp_count)+'.png',costmap_now)
            # np.save('/home/lwt/data_teb_time/global_path/'+str(gp_count)+'.npy',gphat)
            # np.save('/home/lwt/data_teb_time/local_path/'+str(gp_count)+'.npy',dataset)
            # np.save('/home/lwt/data_teb_time/costmap_npy/'+str(gp_count)+'.npy',costmap)
            np.save('/home/lwt/test/global_path/'+str(gp_count)+'.npy',gphat)
            np.save('/home/lwt/test/local_path/'+str(gp_count)+'.npy',dataset)
            cv2.imwrite('/home/lwt/test/costmap/'+str(gp_count)+'.png',costmap_now)
            print("global",gphat)
            print("local",dataset)
            gp_count += 1
 
def collect():
    rospy.init_node("collect", anonymous=True)
    rospy.Subscriber("/move_base/TebLocalPlannerROS/global_plan", Path, get_global_path,queue_size=10)
    rospy.Subscriber("/move_base/TebLocalPlannerROS/local_plan", Path, get_local_path,queue_size=10)
    # rospy.Subscriber("/move_base/local_plan_1", Path, get_local_path,queue_size=10)
    rospy.Subscriber(
                    '/move_base/local_costmap/costmap', OccupancyGrid, callback_costmap, queue_size=10)
    while not rospy.is_shutdown():
        pass
if __name__ == '__main__': 
   
    try:
        collect()
    except rospy.ROSInterruptException:
        pass