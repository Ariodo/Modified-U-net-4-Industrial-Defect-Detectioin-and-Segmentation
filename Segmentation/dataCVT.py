import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset, TensorDataset
from utils import MyDataset

# -- split pic -- #
save_dir = "dataset\CSDD_seg\cropped_data"
def Crop (imgp, mskp, save_file, name, size=1024):
    image = cv2.imread(imgp)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mskp)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    h, w,_ = image.shape
    idx = 0
    for i in range(0, h, size):
        for j in range(0, w, size):
            img = image[i:i+size,j:j+size]
            msk = mask[i:i+size,j:j+size]
            if(img.shape[:2]) == (size,size):
                cv2.imwrite(f"{save_dir}/X_{save_file}/{name}_{idx}.png", img)
                cv2.imwrite(f"{save_dir}/y_{save_file}/{name}_{idx}.png", msk)
                idx += 1
    del image, mask

# -- load data -- #
folder = "dataset\CSDD_seg\\"
xtrain_path = folder+"img/train"
xval_path = folder+"img/val"
xtest_path = folder+"img/test"
ytrain_path = folder+"ground_truth/train"
yval_path = folder+"ground_truth/val"
ytest_path = folder+"ground_truth/test"

xtrain_files = sorted(os.listdir(xtrain_path))
xval_files = sorted(os.listdir(xval_path))
xtest_files = sorted(os.listdir(xtest_path))
ytrain_files = sorted(os.listdir(ytrain_path))
yval_files = sorted(os.listdir(yval_path))
ytest_files = sorted(os.listdir(ytest_path))
'''
for imgf,mskf in zip(xtrain_files,ytrain_files):
    name = imgf.split('.')[0]
    imgp = os.path.join(xtrain_path,imgf)
    mskp = os.path.join(ytrain_path,mskf)
    Crop (imgp, mskp, "train", name, size=1024)
    print(imgf)

for imgf,mskf in zip(xval_files,yval_files):
    name = imgf.split('.')[0]
    imgp = os.path.join(xval_path,imgf)
    mskp = os.path.join(yval_path,mskf)
    Crop (imgp, mskp, "val", name, size=1024)
    print(imgf)
'''
for imgf,mskf in zip(xtest_files,ytest_files):
    name = imgf.split('.')[0]
    imgp = os.path.join(xtest_path,imgf)
    mskp = os.path.join(ytest_path,mskf)
    Crop (imgp, mskp, "test", name, size=1024)
    print(imgf)


