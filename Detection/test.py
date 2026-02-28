import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils import MyDataset, DiceLoss, sample_and_save, HeatmapFocalLoss, TverskyLoss
from torch.utils.data import DataLoader, Dataset
from Unet import U_net
import torch
import torch.nn.functional as F
import torch.nn as nn
import copy
import cv2
import numpy as np
import torchvision
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math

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

def post_processing(heat_map, offset_x, offset_y, wh_w, wh_h, cls_info, thresh, pred, canvas):
    candidate_boxes = []
    candidate_scores = []
    candidate_labels = []
    if not(pred):
        thresh=1
    y_idxs, x_idxs = np.where(heat_map>= thresh)
    #dist_thresh = -100
    #dist_thresh = 100*math.log(thresh+0.5)pred or+ offset_x[y, x]+ offset_y[y, x]
    
    for y, x in zip(y_idxs, x_idxs):
        if not( pred or (offset_x[y, x]<0.5 and offset_x[y, x]>-0.5 and offset_y[y, x]<0.5 and offset_y[y, x]>-0.5)):
            continue 
        score = heat_map[y, x]
        cx, cy = x , y 
        fw, fh = wh_w[y, x], wh_h[y, x]
        
        # 构建框 [x1, y1, x2, y2]
        box = [cx - fw/2, cy - fh/2, cx + fw/2, cy + fh/2]
        candidate_boxes.append(box)
        candidate_scores.append(score)
        candidate_labels.append(cls_info[y, x])

    if len(candidate_boxes) == 0:
        return torch.from_numpy(canvas).permute(2, 0, 1)

    boxes_tensor = torch.tensor(candidate_boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(candidate_scores, dtype=torch.float32)
    #if pred:
    # 2. 执行 NMS 过滤重叠框
    # iou_threshold=0.3 代表重叠超过 30% 就合并
    keep = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.3)
    # 提取 NMS 后的结果
    nms_boxes = [candidate_boxes[i] for i in keep]
    nms_scores = [candidate_scores[i] for i in keep]
    nms_labels = [candidate_labels[i] for i in keep]

    data = [] # 存放 [box, score]
    
    for b, s, l in zip(nms_boxes, nms_scores, nms_labels):
        data.append({'box': b, 'score': s, 'label': l})
    
    # 执行划痕合并 (带有分数保留逻辑)
    #merged = merge_boxes_with_scores(data, dist_thresh=5) 
    if pred:
        dist_thresh = 8
        merged, boxes, scores = merge_boxes_with_scores(data, dist_thresh)
        boxes = torch.tensor(boxes, dtype=torch.float32)
        scores = torch.tensor(scores, dtype=torch.float32)
        keep = torchvision.ops.nms(boxes, scores, iou_threshold=0.3)
        keep = keep[:105]
        merged = [merged[i] for i in keep]
    else:
        merged, boxes, scores = merge_boxes_with_scores(data, dist_thresh=-100)

    return merged

def get_boxes_from_tensor(img_np, heat_map, bias_map, size_map, cls_map, is_pred=True):
    canvas = img_np.copy()
    if(is_pred):
        cls_probs = torch.softmax(cls_map, dim=0)
        cls_info = torch.argmax(cls_probs, dim=0).cpu().numpy()      
    else:
        cls_info = cls_map.int().cpu().numpy() 
    color = (255, 0, 0) if is_pred else (0, 255, 0)
    heat_np = heat_map[0].squeeze(1).cpu().numpy()
    offset_x = bias_map[0].cpu().numpy()
    offset_y = bias_map[1].cpu().numpy()
    wh_w = size_map[0].cpu().numpy()
    wh_w = (np.exp(wh_w)) * 256
    #wh_w = wh_w * 256
    wh_h = size_map[1].cpu().numpy()
    wh_h = (np.exp(wh_h)) * 256
    if(is_pred):#
        wh_h = wh_h*1
        wh_w = wh_w*1
    #wh_h = wh_h * 256
    # 1. 收集所有超过阈值的候选框
    heat_map = heat_np
    thresh_draw = 0.95
    thresh_metric = 0.9
    merged_draw = post_processing(heat_map, offset_x, offset_y, wh_w, wh_h, cls_info, thresh_draw, is_pred, canvas)
    merged_metric = post_processing(heat_map, offset_x, offset_y, wh_w, wh_h, cls_info, thresh_metric, is_pred, canvas)

    # --- 第三阶段：绘制 ---                      
    for item in merged_draw:
        b, s, l = item['box'], item['score'], item['label']
        if is_pred and l == 0: continue
        cv2.rectangle(canvas, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 1)
        #cv2.circle(canvas, (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)), 2, color, -1) 
        cv2.putText(canvas, f"C{l}:{s:.2f}", (int(b[0]), int(max(0, b[1]-5))), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    if(is_pred):
        result = {"boxes":[], "scores":[], "labels":[]}
    else:
        result = {"boxes":[], "labels":[]}

    for item in merged_metric:
        b, s, l = item['box'], item['score'], item['label']
        if(l==0):
            continue
        result["boxes"].append(torch.tensor(b, dtype=torch.float32))
        result["labels"].append(torch.tensor(l, dtype=torch.int64))
        if is_pred: 
            result["scores"].append(torch.tensor(s, dtype=torch.float32))
    results = {
        "boxes": torch.stack(result["boxes"]) if len(result["boxes"]) > 0 else torch.zeros((0, 4), dtype=torch.float32),
        "labels": torch.stack(result["labels"]) if len(result["labels"]) > 0 else torch.zeros(0, dtype=torch.int64)
    }
    if is_pred:
        results["scores"] = torch.stack(result["scores"]) if len(result["scores"]) > 0 else torch.zeros(0)
    return torch.from_numpy(canvas).permute(2, 0, 1), results

def visualize_heatmap_custom(heatmap_tensor):
    # 处理 [8, 1, 1024, 1024]
    heatmaps = heatmap_tensor.squeeze(1).cpu().numpy()
    imgs = []
    for h in heatmaps:
        # 归一化到 0-1 方便可视化
        #h_norm = (h - h.min()) / (h.max() - h.min() + 1e-8)
        #colored = plt.cm.jet(h_norm)[:, :, :3]
        colored = plt.cm.jet(h)[:, :, :3]
        imgs.append(torch.from_numpy(colored).permute(2, 0, 1).float())
    return torchvision.utils.make_grid(torch.stack(imgs), nrow=4)

import cv2
import numpy as np
import torch

def keep_peaks_only(heat, threshold=0.85):
    """
    通过连通域分析，仅保留每个连通区域的中心点，其余位置置零
    """
    # 1. 预处理
    B, C, H, W = heat.shape
    device = heat.device
    
    # 转为 NumPy 处理 (OpenCV)
    heat_np = heat.cpu().numpy()
    # 创建一个全黑的画布，用于存放最终结果
    result_heat = torch.zeros_like(heat)

    for b in range(B):
        # 二值化
        prob_map = heat_np[b, 0]
        binary_mask = (prob_map > threshold).astype(np.uint8) * 255
        
        # 2. 查找连通域
        # num_labels 是连通域数量，centroids 是质心坐标 (x, y)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        
        for k in range(1, num_labels):  # 跳过背景标签 0
            # 获取质心坐标并取整
            cx, cy = int(centroids[k][0]), int(centroids[k][1])
            
            # 边界检查
            cx = min(max(cx, 0), W - 1)
            cy = min(max(cy, 0), H - 1)
            
            # 3. 峰值保持：只在质心位置写回原始的概率值（或者写回 1.0）
            peak_value = heat[b, 0, cy, cx]
            result_heat[b, 0, cy, cx] = peak_value
            
    return result_heat

def sample_and_show(model, test_X, test_y, epoch, device, writer):
    # model.eval()
    # 确保只取前 4 张
    X_batch = test_X[:4].to(device) # [4, 3, 1024, 1024]
    y_batch = test_y[:4].to(device) # [4, 9, 1024, 1024]
    
    patch_size = 256
    B = X_batch.shape[0]
    
    # 1. 准备全局特征图容器 (B, C, 1024, 1024)
    # 根据你的输出通道数：cls(4), prob(1), bias(2), size(2)
    full_prob = torch.zeros((B, 1, 1024, 1024), device=device)
    full_bias = torch.zeros((B, 2, 1024, 1024), device=device)
    full_size = torch.zeros((B, 2, 1024, 1024), device=device)
    full_cls  = torch.zeros((B, 4, 1024, 1024), device=device)

    # 2. 滑动窗口推理
    with torch.no_grad():
        for i in range(0, 1024, patch_size):
            for j in range(0, 1024, patch_size):
                patch = X_batch[:, :, i:i+patch_size, j:j+patch_size]
                out_cls, out_prob, out_bias, out_size = model(patch)
                
                full_prob[:, :, i:i+patch_size, j:j+patch_size] = out_prob
                full_bias[:, :, i:i+patch_size, j:j+patch_size] = out_bias
                full_size[:, :, i:i+patch_size, j:j+patch_size] = out_size
                full_cls[:, :, i:i+patch_size, j:j+patch_size]  = out_cls

        # 全局寻峰处理
        heat = torch.sigmoid(full_prob)
        #hmax = F.max_pool2d(heat, kernel_size=5, stride=1, padding=2)
        #keep = (hmax == heat).float()
        #heat = heat * keep
        heat = keep_peaks_only(heat)

    # 3. 图像反归一化 (准备 4 张原图画布)
    img_nps = (X_batch.permute(0, 2, 3, 1).cpu().numpy() * 0.5 + 0.5) * 255.0
    img_nps = np.ascontiguousarray(img_nps.astype(np.uint8))

    # 4. 逐张图像生成带框的 Tensor
    preds_list = []
    trues_list = []
    pred_boxes = []
    true_boxes = []
    for i in range(B):
        # 预测图绘制
        p_img, p_box = get_boxes_from_tensor(img_nps[i], heat[i], full_bias[i], 
                                            full_size[i], full_cls[i], is_pred=True)
        preds_list.append(p_img)
        pred_boxes.append(p_box)
        # 真实图绘制 (y_batch 结构：0通道是cls, 1是prob, 2-3是bias, 4-5是size)
        t_img, t_box = get_boxes_from_tensor(img_nps[i], y_batch[i, 1:2], y_batch[i, 2:4], 
                                            y_batch[i, 4:6], y_batch[i, 0], is_pred=False)
        trues_list.append(t_img)
        true_boxes.append(t_box)
    
    # 5. 合并并上传至 TensorBoard
    # 前 4 张是预测，后 4 张是 GT，nrow=4 保证它们上下对应
    
    combined = torch.stack(preds_list + trues_list) 
    grid = torchvision.utils.make_grid(combined, nrow=4)
    writer.add_image("Test/Pred_vs_GT", grid, epoch)
    # 热力图展示 (同样拼接 4+4)
    # heat[:4] 是预测热力图，y_batch[:, 1:2] 是真实热力图
    heat_combined = torch.cat([heat, y_batch[:, 1:2]], dim=0)
    colored_heat_grid = visualize_heatmap_custom(heat_combined)
    writer.add_image("Test/Heatmap", colored_heat_grid, epoch)
    print(f"Epoch {epoch}: 图处理完成并上传")
    
    return pred_boxes, true_boxes

from torchmetrics.detection.mean_ap import MeanAveragePrecision
'''
def test(model, test_loader, writer, device):
    # 初始化 mAP 计算器
    # box_format='xyxy' 对应 [x1, y1, x2, y2]
    metric = MeanAveragePrecision(box_format='xyxy', class_metrics=True)
    model.eval()
    for batch_idx, (X, y) in enumerate(test_loader):
        preds_info,targets_info = sample_and_show(model, X, y, batch_idx, device, writer)
        metric.update(preds_info, targets_info)
    # 4. 计算最终结果
    result = metric.compute()
    
    print(f"Final mAP: {result['map']:.4f}")
    print(f"mAP_50: {result['map_50']:.4f}") # IoU=0.5 时的 mAP
    
    # 写入 TensorBoard
    writer.add_scalar("Metrics/mAP", result['map'], 0)
    writer.add_scalar("Metrics/mAP_50", result['map_50'], 0)
    
    return result
'''
def test(model, test_loader, writer, device):
    model.eval()
    
    # 缓存所有预测和真值
    all_preds = []
    all_targets = []
    
    print("正在收集测试集推理结果...")
    for batch_idx, (X, y) in enumerate(test_loader):
        # 这里的 sample_and_show 需要返回当前 batch 的结果列表
        preds_info, targets_info = sample_and_show(model, X, y, batch_idx, device, writer)
        
        all_preds.extend(preds_info)
        all_targets.extend(targets_info)

    # --- 核心分析区：多 IoU 阈值对比 ---
    iou_thresholds = [0.1, 0.3, 0.5]
    print("\n" + "="*30)
    print("多 IoU 阈值分析报告")
    print("="*30)

    for iou in iou_thresholds:
        # 每次初始化一个新的计算器，只看特定的 IoU
        metric = MeanAveragePrecision(box_format='xyxy', iou_thresholds=[iou])
        metric.update(all_preds, all_targets)
        result = metric.compute()
        
        print(f"IoU 阈值 {iou:.1f} -> mAP_50: {result['map_50']:.4f}, mAP: {result['map']:.4f}")
        
        # 将不同阈值的分数记入 TensorBoard 以便对比
        writer.add_scalar(f"Analysis/mAP_at_IoU_{iou}", result['map_50'], 0)

    return result

BATCH_SIZE = 4
Xtest = r"dataset\CSDD_det\images\test2017"
ytest = r"dataset\CSDD_det\tags\test"
test_dataset =  MyDataset(Xtest, ytest, False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_DIM = 9

model = U_net(3,NUM_DIM).to(device)
pth_dict = torch.load(r"Detection\best_model_weights_2.pth")
model.load_state_dict(pth_dict)

import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join("Detection/tests", datetime.now().strftime("%Y%m%d-%H%M%S"))
writer = SummaryWriter(log_dir=log_dir)
test(model, test_loader, writer, device)