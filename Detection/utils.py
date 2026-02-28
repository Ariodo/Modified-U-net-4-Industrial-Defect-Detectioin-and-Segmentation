from torch.utils.data import Dataset
import numpy as np
import torch
import cv2
import os
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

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
        self.aug_withcrop = A.Compose([
            A.RandomCrop(width=256, height=256),
            ToTensorV2()
        ])
        self.aug = A.Compose([
            ToTensorV2()
        ])
        self.img_norm = A.Compose([
            A.Normalize(
                mean=(0.5,), 
                std=(0.5,), 
                max_pixel_value=255.0, 
                p=1.0
            ),
        ])
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        imgp = self.data[idx]
        datap = self.label[idx]
        img = cv2.imread(imgp)
        img = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        img = self.img_norm(image=img)['image']
        #img = cv2.GaussianBlur(img, (5, 5), 0)
        label = np.load(datap)
        # 为了适配增强库，把通道移到最后 (1024, 1024, 6)
        label = label.transpose(1, 2, 0)
        if self.transform:
            augmented = self.aug_withcrop(image=img, mask=label)
            img = augmented['image']
            msk = augmented['mask']
        else:
            augmented = self.aug(image=img, mask=label)
            img = augmented['image']
            msk = augmented['mask']                    
        mask = msk.to(torch.float32).permute(2, 0, 1)
        mask[4:] = torch.log(mask[4:] *4 + 1e-10)
        #mask[4:] = mask[4:]*4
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

class HeatmapFocalLoss(nn.Module):
    def __init__(self, alpha=2, beta=4):
        super(HeatmapFocalLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, gt):
        # 必须确保 pred 是经过 sigmoid 的 0~1 之间的值
        pred = torch.clamp(pred, min=1e-6, max=1-1e-6)
        
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()

        # 背景惩罚权重
        neg_weights = torch.pow(1 - gt, self.beta)

        # --- 注意这里的符号：log(x) 在 x<1 时是负数 ---
        # 我们在这里不加负号，保持它们为负值
        pos_loss = torch.log(pred) * torch.pow(1 - pred, self.alpha) * pos_inds
        neg_loss = torch.log(1 - pred) * torch.pow(pred, self.alpha) * neg_weights * neg_inds

        num_pos = pos_inds.float().sum()
        num_neg = neg_inds.float().sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        if num_pos == 0:
            # 如果没正样本，只取负样本损失的平均
            return -neg_loss / (256 * 256) # 注意这里的负号！
        else:
            # 这里的负号是将上面算出来的负值转正
            return -(pos_loss / num_pos + neg_loss / num_neg)

def iou_loss(pred_boxes, gt_boxes, mask):
    """
    pred_boxes/gt_boxes: [B, H, W, 4] (xmin, ymin, xmax, ymax)
    mask: [B, H, W] 只有中心点位置为 1
    """
    # 只计算有目标的点
    pred = pred_boxes[mask > 0]
    gt = gt_boxes[mask > 0]

    # 计算交集 (Intersection)
    ixmin = torch.max(pred[:, 0], gt[:, 0])
    iymin = torch.max(pred[:, 1], gt[:, 1])
    ixmax = torch.min(pred[:, 2], gt[:, 2])
    iymax = torch.min(pred[:, 3], gt[:, 3])
    
    iw = torch.clamp(ixmax - ixmin, min=0)
    ih = torch.clamp(iymax - iymin, min=0)
    inters = iw * ih

    # 计算并集 (Union)
    uni = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]) + \
          (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) - inters + 1e-7

    iou = inters / uni

    # GIoU 核心：找到包含两个框的最小闭合矩形 (C)
    cxmin = torch.min(pred[:, 0], gt[:, 0])
    cymin = torch.min(pred[:, 1], gt[:, 1])
    cxmax = torch.max(pred[:, 2], gt[:, 2])
    cymax = torch.max(pred[:, 3], gt[:, 3])
    
    area_c = torch.clamp(cxmax - cxmin, min=0) * torch.clamp(cymax - cymin, min=0) + 1e-7
    
    # GIoU = IoU - (C - Union) / C
    giou = iou - (area_c - uni) / area_c
    
    return (1 - giou).mean()

import cv2
import torch
import numpy as np
import torchvision
import cv2
import torch
import numpy as np
import torchvision

import torch.nn.functional as F

def visualize_heatmap(heatmap_tensor):
    """
    将 [B, 1, H, W] 的热力图转换为彩色网格图
    """
    # 转为 numpy: [B, H, W]
    heatmaps = heatmap_tensor.squeeze(1).cpu().numpy()
    imgs = []
    
    for h in heatmaps:
        # 使用 matplotlib 的 jet 映射 (红高蓝低)
        # 这步会将数据转为 [H, W, 4] (RGBA)
        colored = plt.cm.jet(h)[:, :, :3] # 只取 RGB
        imgs.append(torch.from_numpy(colored).permute(2, 0, 1))
        
    return torchvision.utils.make_grid(torch.stack(imgs), nrow=4)

def sample_and_save(model, val_loader, epoch, device, writer):
    model.eval()
    data_iter = iter(val_loader)
    X_val, y_val = next(data_iter)
    X_val = X_val[:4].to(device)
    y_val = y_val[:4].to(device)
    
    with torch.no_grad():
        # 假设 model 输出: cls(4), prob(1), bias(2), size(2)
        out_cls, out_prob, out_bias, out_size = model(X_val)
        
        # --- 核心：MaxPool 寻峰逻辑 ---
        # 1. 对 heatmap 执行 max_pool
        # sigmoid 确保值在 0-1 之间
        heat = torch.sigmoid(out_prob) 
        #hmax = F.max_pool2d(heat, kernel_size=3, stride=1, padding=1)
        
        # 2. 只有当前像素等于 3x3 区域最大值时才保留，否则置 0
        #keep = (hmax == heat).float()
        #heat = heat * keep   # 现在的 heat 只有峰值点有值

    # 图像反归一化
    img_np = (X_val.permute(0, 2, 3, 1).cpu().numpy() * 0.5 + 0.5) * 255.0
    img_np = np.ascontiguousarray(img_np.astype(np.uint8))

    def merge_boxes_with_scores(data_list, dist_thresh=10):
        """
        data_list: [{'box': [x1,y1,x2,y2], 'score': s, 'label': l}, ...]
        """
        if not data_list: return []
        
        # 转换为列表副本，防止修改原数据
        pending = list(data_list)
        final = []
        boxes = []
        scores = []
        while pending:
            curr = pending.pop(0)
            found = False
            
            for i, cand in enumerate(pending):
                # --- 核心修改 1：只有相同类别的框才考虑融合 ---
                if curr['label'] != cand['label']:
                    continue
                
                # --- 核心修改 2：矩形相交逻辑 (保持不变) ---
                if not (curr['box'][2] < cand['box'][0] - dist_thresh or 
                        curr['box'][0] > cand['box'][2] + dist_thresh or 
                        curr['box'][3] < cand['box'][1] - dist_thresh or 
                        curr['box'][1] > cand['box'][3] + dist_thresh):
                    
                    # 合并坐标
                    new_box = [
                        min(curr['box'][0], cand['box'][0]),
                        min(curr['box'][1], cand['box'][1]),
                        max(curr['box'][2], cand['box'][2]),
                        max(curr['box'][3], cand['box'][3])
                    ]
                    # 分数取最大值
                    new_score = max(curr['score'], cand['score'])
                    
                    # --- 核心修改 3：保留原有的 label ---
                    new_label = curr['label'] if curr['score']>cand['score'] else cand['label']
                    
                    pending.pop(i)
                    # 将合并后的新框重新插回队列开头，因为它可能还能和剩下的框合并
                    pending.insert(0, {'box': new_box, 'score': new_score, 'label': new_label})
                    found = True
                    break
            
            # 如果遍历完 pending 都没发现能合并的，说明这个框是独立的
            if not found:
                final.append(curr)
                boxes.append(curr['box'])
                scores.append(curr['score'])

        return final, boxes, scores

    def get_boxes_from_tensor(batch_idx, heat_map, bias_map, size_map, cls_map, is_pred=True):
        canvas = img_np[batch_idx].copy()
        if(is_pred):
            cls_probs = torch.softmax(cls_map[batch_idx], dim=0)
            cls_info = torch.argmax(cls_probs, dim=0).cpu().numpy()      
        else:
            cls_info = cls_map[batch_idx].int().cpu().numpy() 
        color = (255, 0, 0) if is_pred else (0, 255, 0)
        heat_np = heat_map.squeeze(1).cpu().numpy()
        offset_x = bias_map[batch_idx,0].cpu().numpy()
        offset_y = bias_map[batch_idx,1].cpu().numpy()
        wh_w = size_map[batch_idx,0].cpu().numpy()
        wh_w = (np.exp(wh_w)) * 256
        #wh_w = wh_w * 256
        wh_h = size_map[batch_idx,1].cpu().numpy()
        wh_h = (np.exp(wh_h)) * 256
        #wh_h = wh_h * 256
        # 1. 收集所有超过阈值的候选框
        candidate_boxes = []
        candidate_scores = []
        candidate_labels = []
        heat_map = heat_np[batch_idx]
        thresh = 0.95 # 建议降回到 0.5，靠 NMS 说话+offset_x[y, x] +offset_y[y, x] 
        y_idxs, x_idxs = np.where(heat_map> thresh)
        
        for y, x in zip(y_idxs, x_idxs):
            if not(is_pred or (offset_x[y, x]<0.5 and offset_x[y, x]>-0.5 and offset_y[y, x]<0.5 and offset_y[y, x]>-0.5)):
                continue 
            score = heat_map[y, x]
            cx, cy = x, y
            fw, fh = wh_w[y, x], wh_h[y, x]
            
            # 构建框 [x1, y1, x2, y2]
            box = [cx - fw/2, cy - fh/2, cx + fw/2, cy + fh/2]
            candidate_boxes.append(box)
            candidate_scores.append(score)
            candidate_labels.append(cls_info[y, x])

        if len(candidate_boxes) == 0:
            return torch.from_numpy(canvas).permute(2, 0, 1)

        # 2. 执行 NMS 过滤重叠框
        boxes_tensor = torch.tensor(candidate_boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(candidate_scores, dtype=torch.float32)
        # iou_threshold=0.3 代表重叠超过 30% 就合并
        keep = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.3)

        # 提取 NMS 后的结果
        nms_boxes = [candidate_boxes[i] for i in keep]
        nms_scores = [candidate_scores[i] for i in keep]
        nms_labels = [candidate_labels[i] for i in keep]
        #nms_boxes = candidate_boxes
        #nms_scores = candidate_scores
        #nms_labels = candidate_labels

        data = [] # 存放 [box, score]
        
        for b, s, l in zip(nms_boxes, nms_scores, nms_labels):
           data.append({'box': b, 'score': s, 'label': l})
        
        # 执行划痕合并 (带有分数保留逻辑)
        merged, boxes, scores = merge_boxes_with_scores(data, dist_thresh=10)
        boxes = torch.tensor(boxes, dtype=torch.float32)
        scores = torch.tensor(scores, dtype=torch.float32)
        keep = torchvision.ops.nms(boxes, scores, iou_threshold=0.3)
        merged = [merged[i] for i in keep]
        
        # --- 第三阶段：绘制 ---                      
        for item in merged:
            b, s, l = item['box'], item['score'], item['label']
            if is_pred and l == 0: continue
            cv2.rectangle(canvas, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 1)
            cv2.putText(canvas, f"C{l}:{s:.2f}", (int(b[0]), int(max(0, b[1]-5))), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

        return torch.from_numpy(canvas).permute(2, 0, 1)
        
    # 生成对比列表
    preds_list = [get_boxes_from_tensor(i, heat, out_bias, out_size, out_cls, True) for i in range(4)]
    trues_list = [get_boxes_from_tensor(i, y_val[:, 1:2], y_val[:, 2:4], y_val[:, 4:6], y_val[:, 0], False) for i in range(4)]

    combined = torch.stack(preds_list + trues_list) 
    grid = torchvision.utils.make_grid(combined, nrow=4)
    writer.add_image("Val/Pred_vs_GT", grid, epoch)

    colored_heat_grid = visualize_heatmap(torch.concatenate([heat[:4],y_val[:, 1:2]], dim=0))
    writer.add_image("Val/Heatmap_Pred_vs_GT", colored_heat_grid, epoch)

    print("图片已上传至tensorboard")