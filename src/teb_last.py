#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# import dynamic_reconfigure.client
import time
import torch
import random
import rospy
import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from environment import Env
import argparse
import json
from td3.net import MLP, CNN
from td3.rl import Actor, Critic, TD3, ReplayBuffer
parser = argparse.ArgumentParser(description='Jackal navigation simulation')
parser.add_argument('--config', dest='config_path', type=str,
                    default='teb_config.json', help='path to the configuration file')
torch.manual_seed(666)
torch.cuda.manual_seed(666)

args = parser.parse_args()
config_path = args.config_path

# Load config
with open(config_path, 'rb') as f:
    config = json.load(f)

range_dict = {}
delta_range_dict = {}

param_name = config["param_name"]
param_init = config["param_init"]
param_range = config["param_range"]
param_delta_range = config["param_delta_range"]

for n, r in zip(param_name, param_range):
    range_dict[n] = r

for n, r in zip(param_name, param_delta_range):
    delta_range_dict[n] = r

S_DIM = 800
A_DIM = 1
action = [0]
max_action = config["max_action"]
is_training = config["is_training"]
continue_training = config["continue_training"]
MAX_STEPS_TRAINING = config["max_steps_training"]
start_timesteps = config["start_timesteps"]
noise_decay_episode = config["noise_decay_episode"]
batch_size = config["batch_size"]
save_frequency = config["save_frequency"]
init_net_action_noise = config["init_net_action_noise"]
reward_args = config["reward_args"]
weight_outdir = config["weight_outdir"]
writer_outdir = config["writer_outdir"]
change_time = config["change_time"]
init_param = config["init_param"]
writer = SummaryWriter(writer_outdir)
PER = config["PER"]
train_list=[]
test_list=[]
min_state = 5
state = np.zeros((20, 40))
next_state = np.zeros((20, 40))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def scan_callback(scan_data):
    global state,min_state
    
    state1 = np.array(scan_data.ranges[120:600]) 
    state1 = np.where(np.isinf(state1), 5, state1)
    state1 = np.where(np.isnan(state1), 5, state1)
    state1 [state1  > 2] = 5
    min_state = np.mean(sorted(state1)[:10])
    image = np.zeros((20, 40))
    angles = np.linspace(0, 3.14, 480)

    # # 计算x和y的矢量化坐标
    x_coords = state1 * np.cos(angles) + 2
    y_coords = state1 * np.sin(angles)
    img_x = ((x_coords) / 0.1).astype(int) 
    img_y = (y_coords / 0.1).astype(int)
    valid_indices = (0 <= img_x) & (img_x < 40) & (0 <= img_y) & (img_y < 20)
    
    image[19-img_y[valid_indices], img_x[valid_indices]] = 1
    state = image
    


def load_policy(policy, policy_path):
    policy.load(policy_path, "policy")
    policy.exploration_noise = 0
    return policy

def main():
    global state, next_state, min_state,action
    rospy.init_node('teb_close_loop', log_level=rospy.WARN)
    env = Env(is_training=is_training, param_name=param_name,
              param_init=param_init, delta_range_dict=delta_range_dict,
              range_dict=range_dict, reward_args=reward_args)

    
    policy = TD3(S_DIM, A_DIM)

    replay_buffer = ReplayBuffer(800, 1, device=device)
    total_step = 0
    save_time = 0
    episode_num = 0
    total_episode = 1
    success_num = 0

    action = [0.0]*A_DIM

    episode_reward = 0.0
    
    total=1
    ccc=0
   
   
    if is_training:
        print('Training mode')

        while not rospy.is_shutdown():
            
            print("Total Episode ===================================>  " + str(total_episode))
            state1 = env.reset()
      
            one_round_step = 0
            success_flag=0
            episode_reward = 0
            while True:
                if total_step < 1024:
                    for i in range(A_DIM):
                        action[i] = random.uniform(-1, 1) 
                else:
                    action = policy.select_action(state1).reshape(-1).tolist()

                action = np.around(action, decimals=5)
                env.gazebo_sim.unpause()
                start = time.time()
                print("Total step:", total_step)
                print("Action:", action)
              
                env.update_parma(action)
                abc=time.time()
                if(abc -start > 0 and abc -start < 0.5):
                    time.sleep(0.5 - (abc -start))
                
                next_state, reward, done, arrive = env.step()
                print("reward",reward)
                
                writer.add_scalar('Reward', reward, total_step)
                
                episode_reward += reward
                total_step += 1
                next_state = state.copy()
                env.gazebo_sim.pause()
                replay_buffer.add(state.flatten(), action, next_state.flatten(), reward, done or arrive,ccc)

                state1 = next_state

                if total_step >= 1024:
            
                    actor_losses = []
                    critic_losses = []
                    for _ in range(10):
                        actor_loss, critic_loss = policy.train(
                            replay_buffer, batch_size)
                                
                        if actor_loss is not None:
                          
                            actor_losses.append(actor_loss)
                            critic_losses.append(critic_loss)

                    writer.add_scalar(
                        'Training/actor_losses', np.mean(actor_losses), total_step - start_timesteps)
                    writer.add_scalar('Training/critic_losses',
                                    np.mean(critic_losses), total_step - start_timesteps)

                one_round_step += 1
                
                if arrive:
                    result = 'Success'
                else:
                    result = 'Fail'
                    
                if (arrive or done) or one_round_step >= MAX_STEPS_TRAINING/total:
                    print('One Episode Finish | Step: %4i' % one_round_step,
                        '| Time step: %i' % total_step, '|', result)
                    episode_num += 1
                    total_episode += 1
                    if arrive: 
                        success_num += 1
                        success_flag=1
                        
                    
                    writer.add_scalar(
                        'Criteria/episode_reward', episode_reward, episode_num)
                    writer.add_scalar(
                        'Criteria/success_rate', success_flag , episode_num)
                    writer.add_scalar(
                        'Criteria/step_count', one_round_step, episode_num)

                    print('One Episode Done!! | Step: %4i' %
                        one_round_step,  '| Time step: %i' % total_step, '|')
                    if episode_num % save_frequency == 0:
                        policy.save("/home/lwt/test_teb/src/model/", "policy",episode_num)
                        
                        save_time += 1
                    break



if __name__ == '__main__':
    main()
