import rospy
import torch
import random
import matplotlib.pyplot as plt
import time
import threading
import numpy as np
import sys 
import os
from environment import Env
td3_path = '/home/lwt/Reasearch1/td3'
sys.path.insert(0, td3_path)
os.path.abspath(os.path.join('/home/lwt/Reasearch1/td3', 'td3'))
from rl import TD3

from sensor_msgs.msg import LaserScan
from net import ActorMLP, CriticMLP#, MLP
from rl import Actor, Critic, TD3, ReplayBuffer
from std_msgs.msg import Float32MultiArray
torch.manual_seed(666)
torch.cuda.manual_seed(666)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_printoptions(profile="full")
state = np.zeros(720)
next_state = np.zeros(720)
action = [0,0,0,0]
flag = False
min_state = 5

publisher = rospy.Publisher('/move_base/TebLocalPlannerROS/action_topic', Float32MultiArray, queue_size=1)
def initialize_policy():

    state_dim = 720
    action_dim = 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor = Actor(
        head=ActorMLP(state_dim, 2, 50),
        action_dim=action_dim
    ).to(device)
    
    actor_optim = torch.optim.Adam(
        actor.parameters(), 
        lr=0.00001
    )
    input_dim = state_dim
    input_dim += (action_dim)
    critic = Critic(
        head=CriticMLP(input_dim, 2, 50)
    ).to(device)
    
    critic_optim = torch.optim.Adam(
        critic.parameters(), 
        lr=0.00002
    )

    policy = TD3(
        actor, actor_optim, 
        critic, critic_optim, 
        action_range=[-1, 1],
        device=device,
    )

    return policy

def load_policy(policy, policy_path):
    policy.load(policy_path, "policy",60) 
    policy.exploration_noise = 0
    return policy

policy = initialize_policy()
# policy = load_policy(policy, "/home/lwt/Reasearch2/Models/")

def scan_callback(scan_data):
    global state,min_state,flag
    state1 = np.array(scan_data.ranges) 
    state1 [state1  > 2] = 2
    min_state = state1.min()
    state1 = np.where(np.isinf(state1), 2, state1)
    state1 = np.where(np.isnan(state1), 2, state1)
    state = 1 - (state1 / 2)
    flag = True

def main():
    global state, next_state,min_state,action,flag
    rospy.init_node('action_publisher')
    env = Env()
    replay_buffer = ReplayBuffer(720, 4, 256, device=device)
    env.gazebo_sim.initial()
    env.gazebo_sim.create_world(0)
    ccc=299
    total_episode = 1
    episode_num = 1
    success_num = 0
    save_time = 0
    total_step = 0
    episode_reward = 0.0
    success_flag = 0
    rospy.Subscriber("/front/scan", LaserScan, scan_callback)
    while not rospy.is_shutdown():
        print("Total Episode ===================================>  " + str(total_episode))
        env.gazebo_sim.change_world(ccc)
        ccc-=1
        if ccc==250:
            ccc=299
        state1 = env.reset() 
        episode_reward = 0.0
        one_round_step = 0
        while True:
            
            # if total_step < 1024:
            #     for i in range(4):
            #         action[i] = random.uniform(-1, 1) 
            # else:
            action = policy.select_action(state1).reshape(-1).tolist()
            flag = False
            env.gazebo_sim.unpause()
            
            print("action      ",action)
           
            start = time.time()
           
            action_msg = Float32MultiArray()
            action_msg.data = action
            
            publisher.publish(action_msg)
            
            print("total_step     ", total_step)
            reward, done, arrive = env.step(min_state)
            end = time.time()
          
            if(end -start > 0 and end -start < 0.1):
                time.sleep(0.1 - (end -start))
            episode_reward += reward
            next_state = state.copy()  
            print("flag",flag) 
            
            env.gazebo_sim.pause()
            total_step += 1
            writer.add_scalar('Reward', reward, total_step)  
        
            replay_buffer.add(state1, action, next_state, reward, done or arrive, ccc)
            state1 = next_state
            # if 1:
            # if total_step >= 1024 and total_step % 256 == 0:
            if total_step % 256 == 0:
                actor_losses = []
                critic_losses = []
                for _ in range(10):
                    actor_loss, critic_loss = policy.train(replay_buffer, 256)
                    if actor_loss is not None:
                        actor_losses.append(actor_loss)
                        critic_losses.append(critic_loss)
                writer.add_scalar(
                            'Training/actor_losses', np.mean(actor_losses), total_step - 0)
                writer.add_scalar('Training/critic_losses',
                                        np.mean(critic_losses), total_step - 0)

            one_round_step += 1
            if arrive:
                result = 'Success'
            else:
                result = 'Fail'
                
            if (arrive or done) or one_round_step >= 100:
                print('One Episode Finish | Step: %4i' % one_round_step,
                    '| Time step: %i' % total_step, '|', result)

                if arrive: 
                    success_num += 1
                    success_flag += 1
                    break
                    
                # if total_step < 2048:
                #     print('Collect Done!! : Step: %4i' %
                #         one_round_step, '| Time step: %i' % total_step, '|')
                #     episode_reward = 0
                #     success_num = 0
                #     total_episode += 1
                #     break
                
                else:
                    writer.add_scalar(
                        'Criteria/episode_reward', episode_reward, episode_num)
                    writer.add_scalar(
                        'Criteria/success_rate', success_flag/(episode_num), episode_num)
                    writer.add_scalar(
                        'Criteria/step_count', one_round_step , episode_num)

                    print('One Episode Done!! | Step: %4i' %
                        one_round_step,  '| Time step: %i' % total_step, '|')
                    if episode_num % 20 == 0:
                        policy.save("/home/lwt/Reasearch2/Models/", "policy", episode_num)
                        save_time += 1
                    
                    episode_num += 1
                    total_episode += 1
                    break
if __name__ == '__main__':
    main()