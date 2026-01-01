import torch
import torch.nn.functional as F
from tqdm import tqdm
import surface_distance as surfdist
import numpy as np
from torch.utils.data import DataLoader,random_split,ConcatDataset
import cv2
import math

def pixel_accuracy(input, target):
    assert len(input.size()) == 3
    assert len(target.size()) == 3
    N, H, W = target.size()
    return torch.sum(input == target) / (N * H * W)

def jaccard(predict, target):
    jac = 0
    predict  =  predict.type(torch.IntTensor)
    target   = target.type(torch.IntTensor)
    for i in range(predict.shape[0]):
        intersection = torch.sum(predict[i,...]&target[i,...])
        union = torch.sum(predict[i,...]|target[i,...])
        jac += intersection / union
    return jac/predict.shape[0]

def dice_coeff(pred_mask, true_mask):
    intersection = torch.sum(pred_mask * true_mask)
    prediction = torch.sum(pred_mask)
    ground_truth = torch.sum(true_mask)
    
    dice = (2 * intersection) / (prediction + ground_truth)
    return dice.item()

def evaluate1(net, dataloader, device):
    net.eval()
    num_val_batches = len(dataloader)   
    dice_score = 0
    fine_dice_score = 0
    segmap_dice_score = 0

    # iterate over the validation set
    for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
        image, mask_true = batch['image'], batch['mask']
        img_w ,img_h = batch['width'],batch['height']
        
        image = image.to(device=device, dtype=torch.float32)
        mask_true = mask_true.to(device=device, dtype=torch.float)
        
        # --- 关键修改：如果 Mask 是 4 维 (B, 1, H, W)，压缩成 3 维 ---
        if mask_true.ndim == 4:
            mask_true = mask_true.squeeze(1)
        # --------------------------------------------------------

        with torch.no_grad():
            # predict the mask
            shape_class_pred,lmks_pred,fine_lmks,segmap= net(image)
            segmap_pred = segmap.argmax(dim=1)
            
            # --- 关键修改 1：坐标缩放改为 512 ---
            fine_lmks[-1][0][:,0] = (512)*fine_lmks[-1][0][:,0]  
            fine_lmks[-1][0][:,1] = (512)*fine_lmks[-1][0][:,1]  
            points = fine_lmks[-1][0].int().tolist()
            
            # --- 关键修改 2：画布尺寸改为 512x512 ---
            img = torch.zeros(1, 512, 512, dtype=torch.uint8)
            img_np = img.numpy().squeeze()
            points_np = np.array([points], dtype=np.int32)
            cv2.fillPoly(img_np, points_np, 255)
            
            # --- 关键修改 3：使用正确的 device ---
            img = torch.from_numpy(img_np/255).unsqueeze(0).to(device=device, dtype=torch.float32)

            segmap_dice_score += dice_coeff(segmap_pred, mask_true)
            fine_dice_score += dice_coeff(img, mask_true)

    net.train()

    if num_val_batches == 0:
        return 0, 0 # 防止除零
    
    fine_mean_dice_score = fine_dice_score / num_val_batches
    segmap_mean_dice_score = segmap_dice_score / num_val_batches

    return segmap_mean_dice_score,fine_mean_dice_score


def evaluate2(net, dataloader, device):
    net.eval()

    num_val_batches = len(dataloader)   
    ASD = 0
    HD95 = 0
    JAC = 0
    JAC_fine = 0
    ASD_fine = 0
    HD95_fine = 0
    
    for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
        image, mask_true = batch['image'], batch['mask']
        img_w ,img_h = batch['width'],batch['height']

        image = image.to(device=device, dtype=torch.float32)
        mask_true = mask_true.to(device=device, dtype=torch.float)
        
        if mask_true.ndim == 4:
            mask_true = mask_true.squeeze(1)

        with torch.no_grad():
            shape_class_pred,lmks_pred,fine_lmks,segmap= net(image)
            segmap_pred = segmap.argmax(dim=1)
            
            # evaluate2 稍微特殊，它似乎是想恢复到原图尺寸进行评估？
            # 但为了保持一致性，我们这里也先改为 512，或者你如果确实需要原图评估，
            # 需要把 mask_true 也还原回去。鉴于 evaluate1 是训练用的，我们先确保 evaluate2 
            # 逻辑也是基于 Resize 后的图 (512)，否则 mask_true 尺寸不对。
            
            fine_lmks[-1][0][:,0] = (512)*fine_lmks[-1][0][:,0]   
            fine_lmks[-1][0][:,1] = (512)*fine_lmks[-1][0][:,1] 
            points = fine_lmks[-1][0].int().tolist()
            
            # 画布改为 512
            img = torch.zeros(1, 512, 512, dtype=torch.uint8)
            img_np = img.numpy().squeeze()
            points_np = np.array([points], dtype=np.int32)
            cv2.fillPoly(img_np, points_np, 255)
            img = torch.from_numpy(img_np/255).unsqueeze(0).to(device=device, dtype=torch.float32)

            JAC += jaccard(mask_true, segmap_pred)
            JAC_fine += jaccard(mask_true, img)

            mask_true_ASD_HD95 = np.array(mask_true.cpu(), dtype= bool)
            mask_pred_ASD_HD95 = np.array(segmap_pred.cpu(), dtype= bool)
            fine_pred_ASD_HD95 = np.array(img.cpu(), dtype= bool)
            
            # ... (后续 ASD/HD95 计算保持不变，只要尺寸对齐了就不会报错)
            
            surface_distances = surfdist.compute_surface_distances(mask_true_ASD_HD95[0], mask_pred_ASD_HD95[0], spacing_mm=(1.0, 1.0))  
            fine_surface_distances = surfdist.compute_surface_distances(mask_true_ASD_HD95[0], fine_pred_ASD_HD95[0], spacing_mm=(1.0, 1.0))  
            
            avg_surf_dist = surfdist.compute_average_surface_distance(surface_distances)
            avg_surf_dist = (avg_surf_dist[0]+avg_surf_dist[1])/2   
            if math.isnan(avg_surf_dist): continue
            ASD +=  avg_surf_dist
            
            avg_surf_dist_fine = surfdist.compute_average_surface_distance(fine_surface_distances)
            avg_surf_dist_fine = (avg_surf_dist_fine[0]+avg_surf_dist_fine[1])/2   
            if math.isnan(avg_surf_dist_fine): continue
            ASD_fine +=  avg_surf_dist_fine
            
            hd_dist_95 = surfdist.compute_robust_hausdorff(surface_distances, 95)
            HD95 +=  hd_dist_95
            
            hd_dist_95_fine = surfdist.compute_robust_hausdorff(fine_surface_distances, 95)
            HD95_fine +=  hd_dist_95_fine

    if num_val_batches == 0:
        return 0,0,0,0,0,0
        
    JAC = JAC/num_val_batches
    ASD = ASD/num_val_batches
    HD95 = HD95/num_val_batches
    JAC_fine = JAC_fine/num_val_batches
    ASD_fine = ASD_fine/num_val_batches
    HD95_fine = HD95_fine/num_val_batches
    return JAC,ASD,HD95,JAC_fine,ASD_fine,HD95_fine