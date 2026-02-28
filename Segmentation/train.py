import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils import MyDataset, DiceLoss, sample_and_save, TverskyLoss
from torch.utils.data import DataLoader, Dataset, TensorDataset
from Unet import U_net
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import copy


torch.cuda.empty_cache()
dcloss = DiceLoss()
tyloss = TverskyLoss(alpha=0.4, beta=0.6)

def get_adaptive_weights(y_train, num_classes=4):
    """
    针对 2GB 显存优化的自适应权重计算
    """
    # 1. 直接在 GPU 上计算频率，避免 CPU/GPU 数据频繁拷贝
    # bincount 要求输入必须是整型，且只能是一维，所以必须 view(-1)
    counts = torch.bincount(y_train.view(-1), minlength=num_classes).float()
    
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
    weights = torch.clamp(weights, max=20.0)
    
    # 5. 归一化权重（可选，让权重的均值在 1 左右，保持学习率稳定）
    weights = weights / weights.mean()
    
    return weights

# --- 训练循环中使用示例 ---
# weights = get_adaptive_weights_bincount(y_train, num_classes=4)
# loss = F.cross_entropy(outputs, y_train, weight=weights)

train_history = {
    "train_loss":[],
    "train_acc":[],
    "val_acc":[]
}
patience = 100
def train(model, train_loader, val_loader, optimizer, epochs, writer):
    best_val_acc = 0.0
    earlystop_cnt = 0
    train_history = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train() # <--- 必须添加，确保 BatchNorm 和 Dropout 正常工作
        epoch_loss = 0.0
        if(earlystop_cnt>patience):
            return  train_history
        import itertools
        # 1. 截取train_loader的前400个批次limited_
        #limited_train_loader = itertools.islice(train_loader, 1)
        for batch_idx, (X_train, y_train) in enumerate(train_loader):
            X_train, y_train = X_train.to(device), y_train.to(device)

            # 1. 计算自适应权重 (建议在外部定义或优化)
            weights = get_adaptive_weights(y_train)
            # 2. 正确传递权重给 Loss 函数
            criterion = nn.CrossEntropyLoss(weight=weights) 
            
            outputs = model(X_train)
            CEloss = criterion(outputs, y_train)
            #DICEloss = dcloss(outputs, y_train)
            TYloss = tyloss(outputs, y_train)
            loss = CEloss + TYloss*10

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            if batch_idx % 1 == 0:
                with torch.no_grad(): # 计算 Acc 时不需要计算图
                    _, y_pred = outputs.max(1)
                num_correct = (y_pred == y_train).sum()
                # 分母建议加上 1e-6 防止除以 0
                train_acc = num_correct.float() / y_train.numel() 
                train_history["train_loss"].append(loss.item())
                train_history["train_acc"].append(train_acc.item())
                #print(f"Epoch {epoch} | Batch {batch_idx} | CEloss: {CEloss.item():.4f} | DICEloss: {DICEloss.item():.4f} | Acc: {train_acc.item():.4f}")
                print(f"Epoch {epoch} | Batch {batch_idx} | CEloss: {CEloss.item():.4f} | TYloss: {TYloss.item():.4f} | Acc: {train_acc.item():.4f}")
                step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train", loss.item(), step)
                '''
                img = X_train
                truth = y_train
                msk = y_pred
                show(img, msk, truth)
                '''

        # -- 验证阶段 --
        import itertools
        # 1. 截取train_loader的前400个批次
        #limited_val_loader = itertools.islice(val_loader, 1) limited_
        model.eval()
        val_correct = 0
        val_num = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                output = model(X_val)
                _, preds = output.max(1)
                val_correct += (preds == y_val).sum().item()
                val_num += y_val.numel()
        
        val_acc = val_correct / val_num
        train_history["val_acc"].append(val_acc)
        writer.add_scalar("Loss/acc", val_acc, epoch)
        # 学习率调度 (注意：ReduceLROnPlateau 通常监控 Loss)
        scheduler.step(val_acc) 

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),'best_model_weights.pth')
            earlystop_cnt = 0
            print(f"Best acc: {best_val_acc:.4f} Model Saved!")
        else:
            earlystop_cnt += 1
            print(f"No improvement. EarlyStop count: {earlystop_cnt}")
        
        sample_and_save(model, val_loader, epoch, device, writer)

    # 训练结束后加载最佳权重返回
    return  train_history

# 1. 定义增强策略
train_transform1 = A.Compose([    
    #A.HorizontalFlip(p=0.5),          # 翻转
    #A.RandomRotate90(p=0.5),          # 旋转
    #A.ShiftScaleRotate(p=0.5),        # 形变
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
Xtrain = r"dataset\CSDD_seg\img\train"
ytrain = r"dataset\CSDD_seg\ground_truth\train"
Xval = r"dataset\CSDD_seg\img\val"
yval = r"dataset\CSDD_seg\ground_truth\val"
train_dataset =  MyDataset(Xtrain, ytrain, train_transform2)
val_dataset =  MyDataset(Xval, yval, train_transform2)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 4

# -- hyperparameters -- #
from torch.optim import lr_scheduler
LEARNING_RATE = 0.0005
EPOCHS = 100
model = U_net(3,NUM_CLASSES).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join("Segmentation/logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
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

