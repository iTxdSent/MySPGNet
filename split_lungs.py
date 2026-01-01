import cv2
import os
import numpy as np
from glob import glob
from tqdm import tqdm

# --- 配置 ---
# 原始 Mask 路径
SRC_MASK_DIR = "dataset/train/masks"
SRC_IMG_DIR = "dataset/train/imgs"

# 目标路径：我们将创建两个新的子数据集
# 1. 右肺 (解剖学右肺，即图像左侧)
DST_ROOT_R = "dataset_right_lung/train"
# 2. 左肺 (解剖学左肺，即图像右侧)
DST_ROOT_L = "dataset_left_lung/train"

def create_dirs(root):
    os.makedirs(os.path.join(root, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(root, "masks"), exist_ok=True)
    os.makedirs(os.path.join(root, "lmks"), exist_ok=True) # 预留给后续生成点

def split_and_save():
    # 创建目录
    create_dirs(DST_ROOT_R)
    create_dirs(DST_ROOT_L)
    
    mask_files = glob(os.path.join(SRC_MASK_DIR, "*.png"))
    print(f"Found {len(mask_files)} masks. Starting split...")

    for mask_path in tqdm(mask_files):
        # 读取 Mask
        mask = cv2.imread(mask_path, 0)
        basename = os.path.basename(mask_path)
        img_name = basename.replace("_mask", "") # 对应的原图文件名
        
        # 读取原图 (用于复制)
        img_path = os.path.join(SRC_IMG_DIR, img_name)
        if not os.path.exists(img_path):
            continue
        original_img = cv2.imread(img_path)

        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        # 过滤小噪点，只保留最大的两个轮廓 (通常是左肺和右肺)
        # 按面积降序排序
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # 如果只有1个轮廓（可能只有单肺），需要判断它在哪边
        # 如果有 >= 2 个，取前两个
        valid_contours = contours[:2]
        
        height, width = mask.shape
        
        for cnt in valid_contours:
            if cv2.contourArea(cnt) < 500: # 忽略太小的噪点
                continue
                
            # 计算重心来判断是左是右
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            cX = int(M["m10"] / M["m00"])
            
            # 创建单肺 Mask
            single_lung_mask = np.zeros_like(mask)
            cv2.drawContours(single_lung_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            
            # 判断左右 (图像坐标系：x < width/2 是图像左侧 -> 解剖学右肺)
            if cX < width / 2:
                # save to Right Lung Dataset (Anatomical Right)
                target_root = DST_ROOT_R
            else:
                # save to Left Lung Dataset (Anatomical Left)
                target_root = DST_ROOT_L
            
            # 保存 Mask
            cv2.imwrite(os.path.join(target_root, "masks", basename), single_lung_mask)
            # 保存 原图 (原图要复制一份过去)
            cv2.imwrite(os.path.join(target_root, "imgs", img_name), original_img)

if __name__ == "__main__":
    split_and_save()
    print("Done! Data splitted into 'dataset_right_lung' and 'dataset_left_lung'.")