# -*- coding: utf-8 -*-
import copy
import numpy as np
import torch
import math
import time
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
from laser2image import laser2image
import rospy
from std_srvs.srv import Empty
from torch.distributions import Normal
from transformer_model.transformer import TransformerEncoder
from einops import repeat

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_W = 100
IMAGE_H = 100
MAX_LASER_RANGE = 4.0


def weights_init(m):
    if isinstance(m, nn.Conv3d):
        nn.init.kaiming_uniform_(
            m.weight, a=0, mode='fan_in', nonlinearity='relu')
        try:
            nn.init.constant_(m.bias, 0.001)
        except:
            pass
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(
            m.weight, a=0, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(m.bias, 0.001)


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, init_w=3e-3, log_std_min=-20, log_std_max=2):
        super(PolicyNetwork, self).__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.action_range = max_action
        hidden_size=512

        self.linear1=nn.Linear(state_dim,hidden_size)
        self.linear2=nn.Linear(hidden_size,hidden_size)
        self.linear3=nn.Linear(hidden_size,hidden_size)
        self.linear4=nn.Linear(hidden_size,hidden_size)
        
        self.mean_linear=nn.Linear(hidden_size,action_dim)
        self.mean_linear.weight.data.uniform_(-init_w, init_w)
        self.mean_linear.bias.data.uniform_(-init_w, init_w)
     
        self.l_std = nn.Linear(hidden_size, action_dim)
        self.l_std.weight.data.uniform_(-init_w, init_w)
        self.l_std.bias.data.uniform_(-init_w, init_w)

        self.max_action = max_action

    def forward(self, state):

        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = F.relu(self.linear4(x))

        mean = self.mean_linear(x)
        log_std = self.l_std(x) #[5,2]

        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)

        return mean, log_std

    def evaluate(self, state, epsilon=1e-6):
        mean, log_std = self.forward(state)  #both [5,2] 
        std = log_std.exp()

        normal = Normal(0, 1)
        z = normal.sample(mean.shape)
        action_0 = torch.tanh(mean+std*z.to(device))
        action = self.action_range*action_0  #-1到1

        log_prob = Normal(mean, std).log_prob(mean+std*z.to(device)) - \
            torch.log(1.-action_0.pow(2)+epsilon)-np.log(self.action_range)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob, z, mean, log_std

    def get_action(self, state, deterministic):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        print("mean", mean)
        print("std", std)

        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(device)
        action = self.action_range * torch.tanh(mean+std*z)
        action = self.action_range * torch.tanh(mean).detach().cpu().numpy()[
            0] if deterministic else action.detach().cpu().numpy()[0]

        return action


class SoftQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, init_w=3e-3):
        super(SoftQNetwork, self).__init__()
        

        hidden_size=512

        self.linear1=nn.Linear(state_dim+action_dim,hidden_size)
        self.linear2=nn.Linear(hidden_size,hidden_size)
        self.linear3=nn.Linear(hidden_size,hidden_size)
        self.linear4=nn.Linear(hidden_size,1)
        
        self.linear4.weight.data.uniform_(-init_w, init_w)
        self.linear4.bias.data.uniform_(-init_w, init_w)

    def forward(self, state, action):

        x = torch.cat([state,action],1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = self.linear4(x)
        
        return x


class SAC(object):
    def __init__(
        self,
        state_dim=115,
        action_dim=5,
        max_action=1.0,
        discount=0.99,
        tau=0.005,
        policy_noise=0.1,
        noise_clip=0.15,
        policy_freq=2
    ):

        self.soft_q_net1 = SoftQNetwork(state_dim, action_dim).to(device)
        self.soft_q_net2 = SoftQNetwork(state_dim, action_dim).to(device)

        self.target_soft_q_net1 = SoftQNetwork(
            state_dim, action_dim).to(device)
        self.target_soft_q_net2 = SoftQNetwork(
            state_dim, action_dim).to(device)

        self.policy_net = PolicyNetwork(
            state_dim, action_dim, max_action).to(device)
        self.log_alpha = torch.zeros(
            1, dtype=torch.float32, requires_grad=True, device=device)

        self.soft_q_criterion1 = nn.MSELoss()
        self.soft_q_criterion2 = nn.MSELoss()

        soft_q_lr = 3e-4
        policy_lr = 3e-4
        alpha_lr = 3e-4

        self.soft_q_optimizer1 = torch.optim.Adam(
            self.soft_q_net1.parameters(), lr=soft_q_lr)
        self.soft_q_optimizer2 = torch.optim.Adam(
            self.soft_q_net2.parameters(), lr=soft_q_lr)
        self.policy_optimizer = torch.optim.Adam(
            self.policy_net.parameters(), lr=policy_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.max_action = max_action

    def select_action(self, state, deterministic):

        self.policy_net.eval()
        self.policy_net.requires_grad_(False)
        state=torch.from_numpy(state).unsqueeze(0).float().to(device)

        return self.policy_net.get_action(state, deterministic)

    def train(self, replay_buffer, batch_size=100, reward_scale=1, auto_entropy=True, target_entropy=-2, gamma=0.9, soft_tau=1e-2):
   
        self.policy_net.requires_grad_(True)
        self.soft_q_net1.requires_grad_(True)
        self.soft_q_net2.requires_grad_(True)
        self.policy_net.train()
        self.soft_q_net1.train()
        self.soft_q_net2.train()

        state, action, next_state, reward, not_done = replay_buffer.sample(
            batch_size)

        state = torch.from_numpy(state).float().to(device)
        next_state = torch.from_numpy(next_state).float().to(device)
        action = torch.from_numpy(action).float().to(device)
        reward = torch.from_numpy(reward).float().to(device)
        not_done = torch.from_numpy(not_done).float().to(device)

        predicted_q_value1 = self.soft_q_net1(state, action)
        predicted_q_value2 = self.soft_q_net2(state, action)

        new_action, log_prob, z, mean, log_std = self.policy_net.evaluate(
            state)
        new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(
            next_state)
        
        reward = reward_scale*(reward-reward.mean(dim=0)) / (reward.std(dim=0)+1e-6)

        if auto_entropy is True:
            alpha_loss = -(self.log_alpha *
                           (log_prob+target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp()
            print(self.log_alpha,alpha_loss) #lwt
        else:
            self.alpha = 1.
            alpha_loss = 0

        target_q_min = torch.min(self.target_soft_q_net1(next_state, new_next_action),
                                 self.target_soft_q_net2(next_state, new_next_action))-self.alpha*next_log_prob
        # print(reward)
        
        target_q_value = reward+not_done*gamma*target_q_min  ##?? 1-?
        q_value_loss1 = self.soft_q_criterion1(
            predicted_q_value1, target_q_value.detach())
        q_value_loss2 = self.soft_q_criterion2(
            predicted_q_value2, target_q_value.detach())

        self.soft_q_optimizer1.zero_grad()
        q_value_loss1.backward()
        self.soft_q_optimizer1.step()
        self.soft_q_optimizer2.zero_grad()
        q_value_loss2.backward()
        self.soft_q_optimizer2.step()

        # self.critic_loss_viz = q_value_loss1.item()
        
        predicted_new_q_value = torch.min(self.soft_q_net1(state, new_action),
                                          self.soft_q_net2(state, new_action))
        self.critic_loss_viz = predicted_new_q_value.mean()
        policy_loss = (self.alpha*log_prob-predicted_new_q_value).mean()

        self.actor_loss_viz = policy_loss.item()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(
                target_param.data*(1.-soft_tau)+param.data*soft_tau
            )
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(
                target_param*(1.-soft_tau)+param.data*soft_tau
            )

        return self.actor_loss_viz, self.critic_loss_viz

    def save(self, filename):
        torch.save(self.soft_q_net1.state_dict(), filename + "_q1.pt")
        torch.save(self.soft_q_net2.state_dict(), filename + "_q2.pt")
        torch.save(self.policy_net.state_dict(), filename + "_policy.pt")

    def load(self, filename):
        self.soft_q_net1.load_state_dict(torch.load(filename + "_q1.pt"))
        self.soft_q_net2.load_state_dict(torch.load(filename + "_q2.pt"))
        self.policy_net.load_state_dict(torch.load(filename + "_policy.pt"))

        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()

    def eval(self):
        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()
