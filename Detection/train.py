import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils import MyDataset, DiceLoss, sample_and_save, HeatmapFocalLoss, TverskyLoss
from torch.utils.data import DataLoader, Dataset
from Unet import U_net
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import copy

torch.cuda.empty_cache()
htmploss = HeatmapFocalLoss()
tyloss = TverskyLoss(alpha=0.4, beta=0.6)

def get_adaptive_weights(y_train, num_classes=4):
    """
    针对 2GB 显存优化的自适应权重计算
    """
    # 1. 直接在 GPU 上计算频率，避免 CPU/GPU 数据频繁拷贝
    # bincount 要求输入必须是整型，且只能是一维，所以必须 view(-1)
    counts = torch.bincount(y_train.long().reshape(-1), minlength=num_classes).float()
    
    # 2. 如果某个类在当前 batch 没出现，给它一个基础计数 1
    # 这样可以防止产生天文数字级别的权重，导致训练崩溃
    counts = torch.clamp(counts, min=1.0)
    
    # 3. 计算频率
    # 实际上更推荐使用 log 缩放或者有效样本数量缩放，
    # 简单的线性逆频率有时会过于激进
    total_pixels = counts.sum()
    weights = total_pixels / (num_classes * counts)
    
    # 4. 关键：限制权重上限
    # 你的显存小，梯度不稳定，建议将最大权重限制在 10-20 之间
    #weights = torch.clamp(weights, max=200.0)
    
    # 5. 归一化权重（可选，让权重的均值在 1 左右，保持学习率稳定）
    weights = weights / weights.mean()
    
    return weights

def compute_loss(out_cls, out_prob, out_bias, out_size, y, device):
    # --- 1. 类别 Loss ---
    target_cls = y[:, 0, :, :].long() 
    weights = get_adaptive_weights(target_cls) # 假设返回类似 [w0, w1, w2, w3] 的 tensor
    
    criterion = nn.CrossEntropyLoss(weight=weights) 
    CEloss = criterion(out_cls, target_cls)
    TYloss = tyloss(out_cls, target_cls)
    cls_loss = TYloss + CEloss

    # --- 2. Heatmap Loss ---
    y_heat = y[:, 1:2, :, :] 
    out_prob = F.sigmoid(out_prob)
    heatmap_loss = htmploss(out_prob, y_heat) + F.mse_loss(out_prob, y_heat)

    # --- 3. 掩码回归 Loss (关键修改区) ---
    
    # A. 基础掩码：只关注中心点附近的区域
    mask = (y[:, 1:2, :, :] == 1).float() # [B, 1, H, W]
    
    # B. 高效映射像素权重：
    # 这一行替代了你的 for 循环。它会根据 target_cls 中的类别索引，
    # 自动从 weights 中取出对应的权重值，生成一个 [B, H, W] 的权重图。
    #weights = weights/weights.sum()
    pixel_weights = weights[target_cls].unsqueeze(1) # [B, 1, H, W]
    
    # C. 结合掩码与类别权重
    combined_mask = mask * pixel_weights
    
    # 为了保持 Loss 稳定，分母使用权重之和
    # 如果希望回归 Loss 强度不变，可以除以 (combined_mask.sum() + 1e-4)
    num_pos_weighted = combined_mask.sum() + 1e-4 

    # 计算 MSE (不在此处 reduction)
    #diff_bias = F.mse_loss(out_bias, y[:, 2:4, :, :], reduction='none')
    diff_size = F.mse_loss(out_size, y[:, 4:6, :, :], reduction='none')

    # 应用加权掩码并求平均loss_bias*0.1+
    #loss_bias = (diff_bias * combined_mask).sum() / (num_pos_weighted * 2)
    loss_size = (diff_size * combined_mask).sum() / (num_pos_weighted * 2)
    
    reg_loss =  loss_size 
    total_loss = cls_loss*10 + heatmap_loss + reg_loss

    return total_loss, cls_loss, heatmap_loss, reg_loss
# --- 训练循环中使用示例 ---
# weights = get_adaptive_weights_bincount(y_train, num_classes=4)
# loss = F.cross_entropy(outputs, y_train, weight=weights)

train_history = {
    "train_loss":[],
    "train_acc":[],
    "val_acc":[]
}
patience = 15
def train(model, train_loader, val_loader, optimizer, epochs, writer):
    best_val_loss = torch.inf
    earlystop_cnt = 0
    train_history = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train() # <--- 必须添加，确保 BatchNorm 和 Dropout 正常工作
        epoch_loss = 0.0
        if(earlystop_cnt>patience):
            return  train_history
        import itertools
        # 1. 截取train_loader的前400个批次limited_
        #limited_train_loader = itertools.islice(train_loader, 20)limited_
        for batch_idx, (X_train, y_train) in enumerate(train_loader):
            X_train, y_train = X_train.to(device), y_train.to(device)

            out_cls, out_prob, out_bias, out_size = model(X_train)

            loss, cls_loss, heatmap_loss, reg_loss = compute_loss(out_cls, out_prob,  out_bias, out_size, y_train, device)

            optimizer.zero_grad()
            loss.backward()
            #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # 统计
            if batch_idx % 30 == 0:
                print(f"Epoch {epoch} | Total: {loss.item():.2f} | Cls: {cls_loss.item():.2f} | Heat: {heatmap_loss.item():.4f} | Reg: {reg_loss.item():.2f}")
                step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train", loss.item(), step)

        # -- 验证阶段 --
        import itertools
        # 1. 截取train_loader的前400个批次
        #limited_val_loader = itertools.islice(val_loader, 20)limited_
        model.eval()
        val_loss = 0
        for X_val, y_val in val_loader:
            X_val, y_val = X_val.to(device), y_val.to(device)
            with torch.no_grad():
                out_cls, out_prob, out_bias, out_size  = model(X_val)
            loss, cls_loss, heatmap_loss, reg_loss = compute_loss(out_cls, out_prob, out_bias, out_size, y_val, device)
            val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        # 学习率调度 (注意：ReduceLROnPlateau 通常监控 Loss)
        scheduler.step(avg_val_loss) 

        if best_val_loss > avg_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(),'Detection/best_model_weights_2.pth')
            earlystop_cnt = 0
            print(f"Best loss: {avg_val_loss:.4f} Model Saved!")
        else:
            earlystop_cnt += 1
            print(f"No improvement. EarlyStop count: {earlystop_cnt}")
        
        sample_and_save(model, val_loader, epoch, device, writer)

    # 训练结束后加载最佳权重返回
    return  train_history

# 1. 定义增强策略
train_transform1 = A.Compose([    
    A.HorizontalFlip(p=0.5),          # 翻转
    A.RandomRotate90(p=0.5),          # 旋转
    A.ShiftScaleRotate(p=0.5),        # 形变
    A.Resize(height=1024, width=1024, p=1.0),
    A.RandomCrop(256,256),
    A.Normalize(
        mean=(0.5,), 
        std=(0.5,), 
        max_pixel_value=255.0, 
        p=1.0
    ),
    ToTensorV2()                      # 转为 PyTorch 张量
])
train_transform2 = A.Compose([
    A.Resize(height=1024, width=1024, p=1.0),
    A.RandomCrop(256,256),
    A.Normalize(
        mean=(0.5,), 
        std=(0.5,), 
        max_pixel_value=255.0, 
        p=1.0
    ),
    ToTensorV2()                      # 转为 PyTorch 张量
])


BATCH_SIZE = 16
Xtrain = r"dataset\CSDD_det\images\train2017"
ytrain = r"dataset\CSDD_det\tags\train"
Xval = r"dataset\CSDD_det\images\val2017"
yval = r"dataset\CSDD_det\tags\val"
train_dataset =  MyDataset(Xtrain, ytrain, True)
val_dataset =  MyDataset(Xval, yval, True)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_DIM = 9

# -- hyperparameters -- #
from torch.optim import lr_scheduler
LEARNING_RATE = 1e-4
EPOCHS = 100
model = U_net(3,NUM_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join("Detection/logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
writer = SummaryWriter(log_dir=log_dir)
history = train(model, train_loader, val_loader, optimizer, EPOCHS, writer)

# -- training process -- #
'''
import matplotlib.pyplot as plt

plt.subplot(3, 1, 1)
plt.plot(train_history['train_loss'])
plt.title('training loss')
plt.xlabel('Report Iteration')
plt.ylabel('Loss')

plt.subplot(3, 1, 2)
plt.plot(train_history['train_acc'])
plt.title('Classification accuracy in training')
plt.xlabel('Report iteration')
plt.ylabel('Classification accuracy')

plt.subplot(3, 1, 3)
plt.plot(train_history['val_acc'])
plt.title('Classification accuracy in validation')
plt.xlabel('Epoch')
plt.ylabel('Classification accuracy')

plt.tight_layout()
plt.show()
'''

