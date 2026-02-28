import torch
from Unet import U_net
from utils import MyDataset
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import torchvision
import torch.nn.functional as F
import matplotlib.pyplot as plt

Colormap = [(0,0,0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

def sample_and_show(model, X_val, y_val, epoch, device, writer):
    model.eval()
    X_val, y_val = X_val[:4].to(device), y_val[:4].to(device)
 
    with torch.no_grad(): 
        output = model(X_val)
    
    # 2. 获取预测结果 (B, H, W)
    preds = torch.argmax(output, dim=1) 
    
    # 3. 原图反归一化并转为 uint8 (B, C, H, W) -> (B, H, W, C)
    # 假设你的归一化是 (x - 0.5) / 0.5，则反过来是 x * 0.5 + 0.5
    img_np = (X_val.permute(0, 2, 3, 1).cpu().numpy() * 0.5 + 0.5)*255 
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
    grid = torchvision.utils.make_grid(combined, nrow=4)
    
    writer.add_image("Test/Pred_vs_Target", grid, epoch)
    print(f"Epoch {epoch}: 可视化结果已上传至 TensorBoard")

import numpy as np

def calculate_iou_from_cm(cm):
    # 1. 计算每一个类别的 TP, FP, FN
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    
    # 2. 计算每个类别的 IoU
    # 加上 1e-6 防止分母为 0
    iou = tp / (tp + fp + fn + 1e-6)
    
    # 3. 计算 mIoU
    miou = np.mean(iou)
    
    return iou, miou

# 示例：
# ious, miou = calculate_iou_from_cm(cm)

if __name__ == '__main__':
    BATCH_SIZE = 4
    Xtest = r"dataset\CSDD_seg\img\test"
    ytest = r"dataset\CSDD_seg\ground_truth\test"
    test_transform = A.Compose([
    A.Resize(height=1024, width=1024, p=1.0),
    #A.RandomCrop(256,256),
    A.Normalize(
        mean=(0.5,), 
        std=(0.5,), 
        max_pixel_value=255.0, 
        p=1.0
    ),
    ToTensorV2()                      # 转为 PyTorch 张量
    ])
    test_dataset =  MyDataset(Xtest, ytest, test_transform)
    test_loader = DataLoader(test_dataset , batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_CLASSES = 4
    model = U_net(3,NUM_CLASSES).to(device)
    dct = torch.load(r"Segmentation\best_model_weights.pth", map_location=device)
    model.load_state_dict(dct)
    import os
    from datetime import datetime
    from torch.utils.tensorboard import SummaryWriter
    log_dir = os.path.join("Segmentation/tests", datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = SummaryWriter(log_dir=log_dir)
    IOU = []
    mIOU = []
    for batch_idx, (X_test, y_test) in enumerate(test_loader):
        X_test = X_test[:4,:,:,:].to(device) 
        y_test = y_test[:4,:,:].to(device) 
        #sample_and_show(model, X_test, y_test, batch_idx, device, writer)
        #X_val, y_val = X_val[:4].to(device), y_val[:4].to(device)
        
        X_test = X_test.to(device) 
        y_test = y_test.to(device) 
        model.eval()
        with torch.no_grad(): 
            output = model(X_test)
        
        # 2. 获取预测结果 (B, H, W)
        preds = torch.argmax(output, dim=1) 

        real = y_test.flatten().cpu().numpy()
        pred = preds.flatten().cpu().numpy()
    
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(real, pred)
        import seaborn as sns
        import matplotlib.pyplot as plt

        # 假设 classes 是你的类别名称列表，如 ['cat', 'dog', 'background']
        #classes = ['background', 'scratch', 'dot', 'rust']
        #plt.figure(figsize=(10, 8))
        #sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        #plt.xlabel('Predicted')
        #plt.ylabel('True')
        #plt.title('Confusion Matrix')
        #plt.show()

        iou, miou = calculate_iou_from_cm(cm)
        IOU.append(iou)
        mIOU.append(miou)

    iou = np.mean(np.array(IOU),axis=0)
    miou = np.mean(np.array(mIOU),axis=0)
    print(f"IOU: background {iou[0]}, scratch {iou[1]}, dot {iou[2]}, rust{iou[3]}")
    print(f"mIOU: {miou}")
    



