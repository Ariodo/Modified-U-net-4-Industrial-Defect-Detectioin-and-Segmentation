from torch.utils.data import Dataset
import numpy as np
import torch
import cv2
import os
import matplotlib.pyplot as plt

Colormap = [(0,0,0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
def show(img, msk):   
    pic= msk.cpu().detach().numpy()
    img = img.cpu().detach().numpy().transpose(1, 2, 0)
    tag = pic
    h,w = tag.shape
    tag_pic = np.zeros((h, w, 3), dtype=np.uint8)
    if 3 in tag:
        for k in range(4):
            tag_pic[tag == k]=Colormap[k] 
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        # 5. 绘制图像和掩码
        ax.imshow(img) 
        ax.imshow(tag_pic, alpha=0.5)
        ax.axis('off') # 隐藏坐标轴
        plt.show()
        #plt.close(fig)

class MyDataset(Dataset):
    def __init__(self, d_path, l_path, transform=None):
        self.data = [os.path.join(d_path,i)for i in os.listdir(d_path)]
        self.label = [os.path.join(l_path,i)for i in os.listdir(l_path)]
        self.transform = transform
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        imgp = self.data[idx]
        mskp = self.label[idx]
        img = cv2.imread(imgp)
        msk = cv2.imread(mskp)[:,:,0]
        if self.transform:
            augmented = self.transform(image=img, mask=msk)
            img = augmented['image']
            msk = augmented['mask']
            #show(img, msk) 
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        if not isinstance(msk, torch.Tensor):
            msk = torch.from_numpy(msk)
        mask = msk.to(torch.long)
        image = img.to(torch.float32)
        del img, msk    
        return image,mask
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, n_classes=4):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def forward(self, inputs, target):
        # inputs: [Batch, C, H, W] -> Logits
        # target: [Batch, H, W] -> Labels
        
        # 1. 将预测值通过 Softmax 转换为概率分布
        inputs = F.softmax(inputs, dim=1)
        
        # 2. 将标签转换为 One-hot 编码 [Batch, C, H, W]
        target_one_hot = F.one_hot(target, num_classes=self.n_classes).permute(0, 3, 1, 2).float()
        
        # 3. 计算每一类的 Dice
        dims = (0, 2, 3) # 在 Batch, H, W 维度上求和
        intersection = torch.sum(inputs * target_one_hot, dims)
        cardinality = torch.sum(inputs + target_one_hot, dims)
        
        dice_score = (2. * intersection + 1e-6) / (cardinality + 1e-6)
        
        # 返回 1 - Dice 作为损失（我们希望 Dice 越大 Loss 越小）
        return 1 - dice_score[1:].mean()
        #return 1 - dice_score.mean()

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets, num_classes=4):
        # 将 targets 转为 one-hot 编码 [batch, num_classes, H, W]
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        # 将 inputs 转为概率 [batch, num_classes, H, W]
        inputs = F.softmax(inputs, dim=1)
        
        # 计算 TP, FP, FN
        dims = (0, 2, 3)
        tp = (inputs * targets_one_hot).sum(dims)
        fp = (inputs * (1 - targets_one_hot)).sum(dims)
        fn = ((1 - inputs) * targets_one_hot).sum(dims)
        
        tversky_index = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        # 返回所有类别的平均 Loss（也可以结合你之前算的 weights 只针对红色类加权）
        return 1 - tversky_index.mean()

import torch
import torchvision
import numpy as np
Colormap = [(255,255,255), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

def sample_and_save(model, val_loader, epoch, device, writer):
    model.eval()
    # 1. 获取一批数据
    data_iter = iter(val_loader)
    X_val, y_val = next(data_iter)
    
    # 只取前 8 张
    X_val, y_val = X_val[:8].to(device), y_val[:8].to(device)
    
    with torch.no_grad(): 
        output = model(X_val)
    
    # 2. 获取预测结果 (B, H, W)
    preds = torch.argmax(output, dim=1) 
    
    # 3. 原图反归一化并转为 uint8 (B, C, H, W) -> (B, H, W, C)
    # 假设你的归一化是 (x - 0.5) / 0.5，则反过来是 x * 0.5 + 0.5
    img_np = (X_val.permute(0, 2, 3, 1).cpu().numpy() * 0.5 + 0.5) * 255.0
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    
    B, H, W, _ = img_np.shape
    
    # 4. 创建预测彩色图和标签彩色图
    # 这里我们直接创建 NumPy 容器
    pred_color = np.zeros((B, H, W, 3), dtype=np.uint8)
    true_color = np.zeros((B, H, W, 3), dtype=np.uint8)
    
    # 你的 Colormap 应该是类似于 [[0,0,0], [255,0,0], ...] 的列表
    for k in range(len(Colormap)):
        pred_color[preds.cpu().numpy() == k] = Colormap[k]
        true_color[y_val.cpu().numpy() == k] = Colormap[k]

    # 5. 透明度融合 (alpha = 0.5)
    # 公式：result = image * (1 - alpha) + mask * alpha
    alpha = 0.5
    blended_pred = (img_np * (1 - alpha) + pred_color * alpha).astype(np.uint8)
    blended_true = (img_np * (1 - alpha) + true_color * alpha).astype(np.uint8)

    # 6. 转回 TensorBoard 需要的格式 (B, C, H, W) 并拼图
    # 将 NumPy 转回 Torch Tensor
    res_pred = torch.from_numpy(blended_pred).permute(0, 3, 1, 2)
    res_true = torch.from_numpy(blended_true).permute(0, 3, 1, 2)
    
    # 合并显示：上面一排是预测，下面一排是真值
    combined = torch.cat([res_pred, res_true], dim=0) 
    grid = torchvision.utils.make_grid(combined, nrow=8)
    
    writer.add_image("Visual/Pred_vs_Target", grid, epoch)
    print(f"Epoch {epoch}: 可视化结果已上传至 TensorBoard")