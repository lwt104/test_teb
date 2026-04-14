#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(1)  # reproducible
import cv2
from natsort import natsorted
import torchvision.transforms as transforms
from PIL import Image
from torchvision.transforms import InterpolationMode
'''NPY数据格式'''
class MyDataset(Dataset):
    def __init__(self,root):
    
        self.global_npy=[]
        self.traj_npy=[]
        self.map=[]
        files = natsorted(os.listdir('/home/lwt/data/global_path/'))
        for file in files:
            self.global_npy.append(np.load("/home/lwt/data/global_path/"+file))
            
        files1 = natsorted(os.listdir('/home/lwt/data/trajectory/'))  
        for file1 in files1:
            self.traj_npy.append(np.load("/home/lwt/data/trajectory/"+file1))
            
        for root2,dirs2,files2 in os.walk("/home/lwt/data/costmap/"):
            files2.sort()
            for file2 in files2:
                self.map.append(np.load("/home/lwt/data/costmap/"+file2))   
        image_transforms = [
                transforms.Resize((64, 64),InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ] 
        self.image_transforms = transforms.Compose(image_transforms)
              
        
    def __getitem__(self, index): 
        self.traj=[]
        self.t=[]
        self.costmap=[]
        # img = self.image_transforms(self.map[index])  
        hdct= self.traj_npy
        hdct = np.squeeze(hdct)  # 删掉一维的数据，就是把通道数这个维度删除
        self.t=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
        self.traj=hdct[index]/2.5
        self.global_path=np.squeeze(self.global_npy)[index]/2.5
        self.costmap=np.squeeze(self.map)[index]
        self.traj=torch.Tensor(self.traj)
        self.t=torch.Tensor(self.t)
        
      
        return {"traj":self.traj,"t":self.t,"global_path":self.global_path,"costmap":self.costmap}
    def __len__(self):
        return np.array(self.traj_npy).shape[0] #返回数据的总个数,96
        
 
