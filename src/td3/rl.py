# import copy
# import pickle
# from os.path import join

# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class Actor(nn.Module):
#     def __init__(self, head, action_dim):
#         super(Actor, self).__init__()
#         self.head = head
#         self.fc = nn.Linear(self.head.feature_dim, action_dim)
#     def forward(self, state):
#         a = self.head(state)
#         return torch.tanh(self.fc(a))


# class Critic(nn.Module):
#     def __init__(self, head):
#         super(Critic, self).__init__()

#         # Q1 architecture
#         self.head1 = head
#         self.fc1 = nn.Linear(self.head1.feature_dim, 1)

#         # Q2 architecture
     
#         self.head2 = copy.deepcopy(head)
#         self.fc2 = nn.Linear(self.head2.feature_dim, 1)

#     def forward(self, state, action):
#         state1 = state
#         sa1 = torch.cat([state1, action], 1)

#         state2 = state
#         sa2 = torch.cat([state2, action], 1)

#         q1 = self.head1(sa1)
#         q1 = self.fc1(q1)

#         q2 = self.head2(sa2)
#         q2 = self.fc2(q2)
#         return q1, q2

#     def Q1(self, state, action):
#         sa = torch.cat([state, action], 1)

#         q1 = self.head1(sa)
#         q1 = self.fc1(q1)
#         return q1


# class TD3(object):
#     def __init__(
#             self,
#             actor,
#             actor_optim,
#             critic,
#             critic_optim,
#             action_range,
#             device="cpu",
#             gamma=0.99,
#             tau=0.005,
#             policy_noise=0.2,
#             noise_clip=0.5,
#             n_step=4,
#             update_actor_freq=2,
#             exploration_noise=0.1
#     ):

#         self.actor = actor
#         self.actor_target = copy.deepcopy(self.actor)
#         self.actor_optimizer = actor_optim

#         self.critic = critic
#         self.critic_target = copy.deepcopy(self.critic)
#         self.critic_optimizer = critic_optim

#         self.gamma = gamma
#         self.tau = tau
#         self.policy_noise = policy_noise
#         self.noise_clip = noise_clip
#         self.update_actor_freq = update_actor_freq
#         self.exploration_noise = exploration_noise
#         self.device = device
#         self.n_step = n_step

#         self.total_it = 0
#         self.action_range = action_range
#         self._action_scale = torch.tensor(
#             (action_range[1] - action_range[0]) / 2.0, device=self.device)
#         self._action_bias = torch.tensor(
#             (action_range[1] + action_range[0]) / 2.0, device=self.device)

#     def select_action(self, state):
#         state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
#         action = self.actor(state).cpu().data.numpy().flatten()
#         action += np.random.normal(0, self.exploration_noise, size=action.shape)
#         action *= self._action_scale.cpu().data.numpy()
#         action += self._action_bias.cpu().data.numpy()
#         return action

#     def train(self, replay_buffer, batch_size=256):
#         self.total_it += 1

#         # Sample replay buffer ("task" for multi-task learning)
#         state, action, next_state, reward, not_done, task, ind = replay_buffer.sample(
#             batch_size)

#         next_state, reward, not_done, gammas = replay_buffer.n_step_return(self.n_step, ind, self.gamma)

#         with torch.no_grad():
#             # Select action according to policy and add clipped noise
#             noise = (
#                 torch.randn_like(action) * self.policy_noise
#             ).clamp(-self.noise_clip, self.noise_clip)

#             next_action = (self.actor_target(next_state) + noise).clamp(-1, 1)

#             # Compute the target Q value
#             target_Q1, target_Q2 = self.critic_target(next_state, next_action)
#             target_Q = torch.min(target_Q1, target_Q2)
#             target_Q = reward + not_done * gammas * target_Q

#         # Get current Q estimates
#         action -= self._action_bias
#         action /= self._action_scale  # to range of -1, 1
#         current_Q1, current_Q2 = self.critic(state, action)

#         # Compute critic loss
#         critic_loss = F.mse_loss(current_Q1, target_Q) + \
#             F.mse_loss(current_Q2, target_Q)

#         # Optimize the critic
#         self.critic_optimizer.zero_grad()
#         critic_loss.backward()
#         self.critic_optimizer.step()

#         actor_loss = None
#         # Delayed policy updates
#         if self.total_it % self.update_actor_freq == 0:

#             # Compute actor losse
#             actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

#             # Optimize the actor
#             self.actor_optimizer.zero_grad()
#             actor_loss.backward()
#             self.actor_optimizer.step()

#             # Update the frozen target models
#             for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
#                 target_param.data.copy_(
#                     self.tau * param.data + (1 - self.tau) * target_param.data)

#             for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
#                 target_param.data.copy_(
#                     self.tau * param.data + (1 - self.tau) * target_param.data)

#         actor_loss = actor_loss.item() if actor_loss is not None else None
#         critic_loss = critic_loss.item()
#         return self.grad_norm(self.actor), self.grad_norm(self.critic), actor_loss, critic_loss

#     def grad_norm(self, model):
#         total_norm = 0
#         for p in model.parameters():
#             param_norm = p.grad.data.norm(2).item() if p.grad is not None else 0
#             total_norm += param_norm ** 2
#         total_norm = total_norm ** (1. / 2)
#         return total_norm

#     def save(self, dir, filename,i):
#         self.actor.to("cpu")
#         with open(join(dir, filename + "_actor" + str(i)), "wb") as f:
#             pickle.dump(self.actor.state_dict(), f)
#         with open(join(dir, filename + "_noise" + str(i)), "wb") as f:
#             pickle.dump(self.exploration_noise, f)
#         self.actor.to(self.device)

#     def load(self, dir, filename):
#         with open(join(dir, filename + "_actor"), "rb") as f:
#             self.actor.load_state_dict(pickle.load(f))
#             self.actor_target = copy.deepcopy(self.actor)
#         with open(join(dir, filename + "_noise"), "rb") as f:
#             self.exploration_noise = pickle.load(f)


# class ReplayBuffer(object):
#     def __init__(self, state_dim, action_dim, max_size=int(1e6), device="cpu"):
#         self.max_size = max_size
#         self.ptr = 0
#         self.size = 0
#         self.mean, self.std = 0.0, 1.0

#         self.state = np.zeros((max_size, state_dim))
#         self.action = np.zeros((max_size, action_dim))
#         self.next_state = np.zeros((max_size, state_dim))
#         self.reward = np.zeros((max_size, 1))
#         self.not_done = np.zeros((max_size, 1))
#         self.task = np.zeros((max_size, 1))

#         self.device = device

#     def add(self, state, action, next_state, reward, done, task):
#         self.state[self.ptr] = state
#         self.action[self.ptr] = action
#         self.next_state[self.ptr] = next_state
#         self.reward[self.ptr] = reward # (reward - 0.02478) / 6.499
#         self.not_done[self.ptr] = 1. - done
#         self.task[self.ptr] = task

#         self.ptr = (self.ptr + 1) % self.max_size
#         self.size = min(self.size + 1, self.max_size)

#         if self.ptr == 1000:
#             rew = self.reward[:1000]
#             self.mean, self.std = rew.mean(), rew.std()
#             if np.isclose(self.std, 0, 1e-2):
#                 self.mean, self.std = 0.0, 1.0

#     def sample(self, batch_size):
#         ind = np.random.randint(0, self.size, size=batch_size)

#         return (
#             torch.FloatTensor(self.state[ind]).to(self.device),
#             torch.FloatTensor(self.action[ind]).to(self.device),
#             torch.FloatTensor(self.next_state[ind]).to(self.device),
#             torch.FloatTensor(self.reward[ind]).to(self.device),
#             torch.FloatTensor(self.not_done[ind]).to(self.device),
#             torch.FloatTensor(self.task[ind]).to(self.device),
#             ind)

#     def n_step_return(self, n_step, ind, gamma):
#         reward = []
#         not_done = []
#         next_state = []
#         gammas = []
#         for i in ind:
#             n = 0
#             r = 0
#             for _ in range(n_step):
#                 idx = (i + n) % self.size
#                 r += (self.reward[idx] - self.mean) / self.std * gamma ** n
#                 if not self.not_done[idx]:
#                     break
#                 n = n + 1
#             next_state.append(self.next_state[idx])
#             not_done.append(self.not_done[idx])
#             reward.append(r)
#             gammas.append([gamma ** (n + 1)])
#         next_state = torch.FloatTensor(np.array(next_state)).to(self.device)
#         not_done = torch.FloatTensor(np.array(not_done)).to(self.device)
#         reward = torch.FloatTensor(np.array(reward)).to(self.device)
#         gammas = torch.FloatTensor(np.array(gammas)).to(self.device)
#         return next_state, reward, not_done, gammas
import copy
import pickle
from os.path import join

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
MAX_LASER_RANGE = 4.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def weights_init(m):
    if isinstance(m, nn.Conv3d):
        nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
        try:
            nn.init.constant_(m.bias, 0.001)
        except:
            pass
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(m.bias, 0.001)

class Attention(nn.Module):
    def __init__(self, in_dim: int):
        super(Attention, self).__init__()
        self.query = nn.Linear(in_dim, in_dim)
        self.key = nn.Linear(in_dim, in_dim)
        self.value = nn.Linear(in_dim, in_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Calculate attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(Q.shape[-1], dtype=torch.float32))
        
        # Calculate attention weights
        attention_weights = self.softmax(attention_scores)
        
        # Apply attention weights to values
        attention_output = torch.matmul(attention_weights, V)
        
        return attention_output

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()

        self.group1 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1),  #4*1*40*80
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))) # 1 * 1 * 40 * 80 => 4 * 1 * 20 * 40   
        
        self.group2 = nn.Sequential(
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 4 * 1 * 20 * 40 => 8 * 1 * 10 * 20   

        self.group3 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 8 * 1 * 10 * 20 => 16 * 1 * 5 * 10

      
        self.l_lidar_state = nn.Linear(8 * 1 * 5 * 10, 256)
        self.attention = Attention(16 * 5 * 10)
        self.l0 = nn.Linear(256, 64)
       
        self.l3 = nn.Linear(64, action_dim)
        self.max_action = max_action
        self.save_time = 0
        
    def forward(self, image):

        lidar_state = image.reshape(-1,1,20,40)
        
        lidar_state = F.leaky_relu(self.group1(lidar_state))
        lidar_state = F.leaky_relu(self.group2(lidar_state))
        # lidar_state = F.leaky_relu(self.group3(lidar_state))

        lidar_state = lidar_state.view(-1, 8 * 1 * 5 * 10)
        
        # lidar_state = self.attention(lidar_state)
        lidar_state = F.leaky_relu(self.l_lidar_state(lidar_state)) # 32 * 1 * 5 * 10 => 256
        lidar_state = F.leaky_relu(self.l0(lidar_state)) # 256 => 256

        return torch.tanh(self.l3(lidar_state)) # 64 => 5 action

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        # Q1 architecture

        self.group1_1 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))) # 1 * 10 * 80 * 160 => 4 * 5 * 40 * 80
        
        self.group2_1 = nn.Sequential(
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 4 * 5 * 40 * 80 => 8 * 2 * 20 * 40

        self.group3_1 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 8 * 2 * 20 * 40 => 16 * 1 * 10 * 20

        self.l_lidar_state_1 = nn.Linear(8 * 1 * 5 * 10, 256)
        self.l_action_1 = nn.Linear(action_dim, 32)
        self.attention_1 = Attention(16 * 5 * 10)
        self.attention_2 = Attention(16 * 5 * 10)
        self.l1_1 = nn.Linear(256, 64)
        self.l2_1 = nn.Linear(64 + 32,  1)


        # Q2 architecture

        self.group1_2 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))) # 1 * 10 * 80 * 160 => 4 * 5 * 40 * 80
        
        self.group2_2 = nn.Sequential(
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 4 * 5 * 40 * 80 => 8 * 2 * 20 * 40

        self.group3_2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))) # 8 * 2 * 20 * 40 => 16 * 1 * 10 * 20

        
   
        self.l_lidar_state_2 = nn.Linear(8 * 1 * 5 * 10, 256)
        self.l_action_2 = nn.Linear(action_dim, 32)

        self.l1_2 = nn.Linear(256, 64)
        self.l2_2 = nn.Linear(64 + 32,  1)

    def forward(self, lidar_ego_image, action):

        lidar_state = lidar_ego_image.reshape(-1,1,20,40)

        # Q1 
        lidar_state_1 = F.leaky_relu(self.group1_1(lidar_state))
        lidar_state_1 = F.leaky_relu(self.group2_1(lidar_state_1))
        # lidar_state_1 = F.leaky_relu(self.group3_1(lidar_state_1))
    
        lidar_state_1 = lidar_state_1.view(-1, 8 * 1 * 5 * 10)
        # lidar_state_1 = self.attention_1(lidar_state_1)
        lidar_state_1 = F.leaky_relu(self.l_lidar_state_1(lidar_state_1)) # 16 * 1 * 5 * 10 => 256
        lidar_state_1 = F.leaky_relu(self.l1_1(lidar_state_1)) # 256 => 256


        action_1 = F.leaky_relu(self.l_action_1(action)) # 2 => 32

        sa1 = torch.cat([lidar_state_1, action_1], dim=1)
        q1 = F.leaky_relu(self.l2_1(sa1))
       

        # Q2 
        lidar_state_2 = F.leaky_relu(self.group1_2(lidar_state))
        lidar_state_2 = F.leaky_relu(self.group2_2(lidar_state_2))
        # lidar_state_2 = F.leaky_relu(self.group3_2(lidar_state_2))
     

        lidar_state_2 = lidar_state_2.view(-1, 8 * 1 * 5 * 10)
        # lidar_state_2 = self.attention_2(lidar_state_2)
        lidar_state_2 = F.leaky_relu(self.l_lidar_state_2(lidar_state_2)) # 16 * 1 * 5 * 10 => 256
        lidar_state_2 = F.leaky_relu(self.l1_2(lidar_state_2)) # 256 => 256


        action_2 = F.leaky_relu(self.l_action_2(action)) # 2 => 32

        sa2 = torch.cat([lidar_state_2, action_2], dim=1)
        q2 = F.leaky_relu(self.l2_2(sa2))
       

        return q1, q2

    def Q1(self, lidar_ego_image, action):

        lidar_state = lidar_ego_image.reshape(-1,1,20,40)

        # Q1 
        lidar_state_1 = F.leaky_relu(self.group1_1(lidar_state))
        lidar_state_1 = F.leaky_relu(self.group2_1(lidar_state_1))

        lidar_state_1 = lidar_state_1.view(-1, 8 * 1 * 5 * 10)
        lidar_state_1 = F.leaky_relu(self.l_lidar_state_1(lidar_state_1)) # 16 * 1 * 5 * 10 => 256
        lidar_state_1 = F.leaky_relu(self.l1_1(lidar_state_1)) # 256 => 256

        action_1 = F.leaky_relu(self.l_action_1(action)) # 2 => 32

        sa1 = torch.cat([lidar_state_1, action_1], dim=1)
        q1 = F.leaky_relu(self.l2_1(sa1))

        return q1


class TD3(object):
    def __init__(
        self,
        state_dim=800,
        action_dim=1,
        max_action=1.0,
        discount=0.99, #0.99,
        tau=0.005,
        policy_noise=0.1,
        noise_clip=0.15,
        policy_freq=2
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor.apply(weights_init)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-5)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic.apply(weights_init)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=2e-5)

        self.scheduler_actor = lr_scheduler.StepLR(self.actor_optimizer, 50, 0.99)
        self.scheduler_critic = lr_scheduler.StepLR(self.critic_optimizer, 50, 0.99)
        
        self.max_action = max_action
        self.discount = discount
        self.gamma =0.99# 0.99
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        
        self.critic_loss_viz = 0
        self.actor_loss_viz = 0

        self.total_it = 0
        self.save_time = 0
        

    def select_action(self, state):
        self.actor.to(torch.float32).to(device)
        state1 = torch.from_numpy(state).float().cuda() 
        state1 = state1.unsqueeze(0).to(device)
        action = self.actor(state1).cpu().data.numpy().flatten()
        return action

    def train(self, replay_buffer, batch_size=256):
        self.actor.train()
        self.critic.train()
        self.total_it += 1

        # Sample replay buffer ("task" for multi-task learning)
        state, action, next_state, reward, not_done, task, ind = replay_buffer.sample(
            batch_size)
        # next_state, reward, not_done, gammas = replay_buffer.n_step_return(4, ind, self.gamma)
        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_action = (self.actor_target(next_state) + noise).clamp(-1, 1)

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.gamma * target_Q

     
        current_Q1, current_Q2 = self.critic(state, action)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        self.critic_loss_viz = critic_loss.item()
        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1)
        self.critic_optimizer.step()

        actor_loss = None
        # Delayed policy updates
        if self.total_it % self.policy_freq == 0:

            # Compute actor losse
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            self.actor_loss_viz = actor_loss.item()
            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1)
            self.actor_optimizer.step()

            # Update the frozen target models
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data)
                
        return self.actor_loss_viz, self.critic_loss_viz

    def grad_norm(self, model):
        total_norm = 0
        for p in model.parameters():
            param_norm = p.grad.data.norm(2).item() if p.grad is not None else 0
            total_norm += param_norm ** 2
        total_norm = total_norm ** (1. / 2)
        return total_norm

    def save(self, dir, filename,i):
        self.actor.to("cpu")
        with open(join(dir, filename + "_actor" + str(i)), "wb") as f:
            pickle.dump(self.actor.state_dict(), f)
        self.actor.to(self.device)

    def load(self, dir, filename,i):
        with open(join(dir, filename + f"_actor{i}"), "rb") as f:
            self.actor.load_state_dict(pickle.load(f))
            self.actor_target = copy.deepcopy(self.actor)


class ReplayBuffer(object):
    def __init__(self, state_dim, action_dim, max_size=int(1e6), device="cpu"):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.mean, self.std = 0.0, 1.0

        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))
        self.task = np.zeros((max_size, 1))
        self.priority = np.zeros((max_size,), dtype=np.float32) ##

        self.device = device

    def add(self, state, action, next_state, reward, done, task):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward # (reward - 0.02478) / 6.499
        self.not_done[self.ptr] = 1. - done
        self.task[self.ptr] = task
        self.priority[self.ptr] = abs(reward) + done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

        if self.ptr == 1000:
            rew = self.reward[:1000]
            self.mean, self.std = rew.mean(), rew.std()
            if np.isclose(self.std, 0, 1e-2):
                self.mean, self.std = 0.0, 1.0

    def sample(self, batch_size):
        if self.size == self.max_size:
            priority = self.priority
        else:
            priority = self.priority[:self.size]
        prob = priority / priority.sum()
        ind = np.random.choice(self.size, batch_size, p=prob)
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.not_done[ind]).to(self.device),
            torch.FloatTensor(self.task[ind]).to(self.device),
            ind)