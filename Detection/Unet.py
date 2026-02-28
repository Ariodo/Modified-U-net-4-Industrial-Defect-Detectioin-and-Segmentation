import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.optim as optim

class DownSample (nn.Module):

    def __init__(self, in_channel,out_channel):
        super(DownSample, self).__init__()
        self.conv1 = nn.Conv2d(out_channel, out_channel, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.down = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 4, 2, 1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True)
        )
    
    def forward(self, x):
        o1 = self.down(x)
        o2 = F.leaky_relu(self.bn1(self.conv1(o1)),0.1)
        out = F.leaky_relu(self.bn2(self.conv2(o2)),0.1)
        return out

class UpSample (nn.Module):
    
    def __init__(self, in_channel,out_channel):
        super(UpSample, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channel, out_channel, 4, 2, 1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True)
        )
    
    def forward(self, x, s):
        o1 = self.up(x)
        temp = torch.cat((o1,s),dim=1)
        o2 = F.leaky_relu(self.bn1(self.conv1(temp)),0.1)
        out = F.leaky_relu(self.bn2(self.conv2(o2)),0.1)
        return out

class U_net(nn.Module):

    def __init__(self, in_channel, out_channel):
        super(U_net, self).__init__()
        self.conv1 = nn.Conv2d(in_channel,32,3,1,1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32,32,3,1,1)
        self.bn2 = nn.BatchNorm2d(32)
        self.ds1 = DownSample(32, 64)
        self.ds2 = DownSample(64, 128)
        self.ds3 = DownSample(128, 256)
        self.ds4 = DownSample(256, 512)
        self.drop = nn.Dropout2d(0.5)
        self.us1 = UpSample(512, 256)
        self.us2 = UpSample(256, 128)
        self.us3 = UpSample(128, 64)
        self.us4 = UpSample(64, 32)
        self.cls_head = nn.Conv2d(32, 4, kernel_size=1)   # 4个分类
        self.heat_head = nn.Conv2d(32, 1, kernel_size=1)  # 1个中心点
        self.bias_head = nn.Conv2d(32, 2, kernel_size=1)   # 2个偏移 + 2个宽高
        self.size_head = nn.Conv2d(32, 2, kernel_size=1)   # 2个偏移 + 2个宽高
        import math
        prob = 0.001 # 初始期望背景概率
        self.heat_head.bias.data.fill_(-math.log((1 - prob) / prob))
    
    def forward(self,x):
        y1 = F.leaky_relu(self.bn1(self.conv1(x)),0.1)
        o = F.leaky_relu(self.bn2(self.conv2(y1)),0.1)
        o1 = self.ds1(o)
        o2 = self.ds2(o1)
        o3 = self.ds3(o2)
        o4 = self.ds4(o3)
        o5 = self.us1(o4,o3)
        o6 = self.us2(o5,o2)
        o7 = self.us3(o6,o1)
        o8 = self.us4(o7,o)
        out_cls = self.cls_head(o8)
        out_prob = self.heat_head(o8)
        out_bias = self.bias_head(o8)
        #out_size = F.sigmoid(self.size_head(o8))
        #out_bias = self.bias_head(o8)
        out_size = self.size_head(o8)
        return out_cls, out_prob, out_bias, out_size
    
# ———— 测试 ———— #
'''
x = torch.randx = torch.rand(4,3,1024,1024)
model = U_net(in_channel=3,num_class=4)
y= model(x)
print(y)
print(y.shape)
'''
