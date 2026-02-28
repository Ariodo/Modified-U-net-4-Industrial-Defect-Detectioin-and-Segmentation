import numpy as np
import os


def heatmap_gen(Heatmap, tag, x, y, w, h, alpha):
    xmin = int(max(0, np.floor((x - 0.5 * alpha * w) * 1024)))
    xmax = int(min(1024, np.ceil((x + 0.5 * alpha * w) * 1024)))
    ymin = int(max(0, np.floor((y - 0.5 * alpha * h) * 1024)))
    ymax = int(min(1024, np.ceil((y + 0.5 * alpha * h) * 1024)))
    centroid_x = x*1024
    centroid_y = y*1024
    sigma_x = max(1, (w * 1024) / 2) 
    sigma_y = max(1, (h * 1024) / 2)
    for Y in range(ymin, ymax, 1): 
        for X in range(xmin, xmax, 1):
            Heatmap[0,Y,X] = int(tag)+1
            # 使用椭圆高斯公式: exp(-( (dx^2/(2*sx^2)) + (dy^2/(2*sy^2)) ))
            dx2 = (X + 0.5 - centroid_x)**2
            dy2 = (Y + 0.5 - centroid_y)**2
            #weight = np.exp(-1 * ( (dx2 / (2 * sigma_x**2)) + (dy2 / (2 * sigma_y**2)) ))
            weight = 1
            bias_x = (centroid_x-X)
            bias_y = (centroid_y-Y)
            #weight = 1
            #if(abs(bias_x)<=0.5 and abs(bias_y)<=0.5):
                #weight = 1
            Heatmap[1,Y,X] = weight
            Heatmap[2,Y,X] = bias_x
            Heatmap[3,Y,X] = bias_y
            Heatmap[4,Y,X] = w
            Heatmap[5,Y,X] = h

def load(Heatmap, label_path):    
    if not os.path.exists(label_path): return
    with open(label_path, "r") as f:
        for line in f:
            data = line.strip().split()
            if not data: continue
            # YOLO 格式: cls, x, y, w, h
            tag, x, y, w, h = map(float, data)
            heatmap_gen(Heatmap, tag, x, y, w, h, 1)

label_path = r"dataset\CSDD_det\labels\test2017"
tag_path = r"dataset\CSDD_det\tags\test"

for file in os.listdir(label_path):
    name = file.split('.')[0]+'.npy'
    pth = os.path.join(label_path,file)
    Heatmap = np.zeros((6,1024,1024),dtype=np.float32)
    load(Heatmap, pth)
    np.save(os.path.join(tag_path,name), Heatmap)
    print(f"{name} saved!")


