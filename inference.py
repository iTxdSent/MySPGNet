import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from glob import glob
from tqdm import tqdm
from fusion_net.net import SPGNet

# --- 核心配置 ---
CONFIG = {
    # 权重路径
    "checkpoint_path": "/data0/users/liuxiangdong/code/spgnet/checkpoint/checkpoint_epoch146.pth",
    
    # 默认值 (如果自动检测失败会用这些)
    "force_k": 13,          
    "n_evecs": 35,          
    
    "number_points": 128,   
    "in_channels": 3,       
    "target_size": 512,     

    # 推理路径
    "input_img_dir": "/data0/users/liuxiangdong/data/SVCIVC/test/images",  
    "output_mask_dir": "/data0/users/liuxiangdong/code/spgnet/inference_results/svc_masks_512_auto",
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_dummy_shape_prior(k, n_evecs, number_points):
    """
    生成占位先验
    """
    dummy = torch.zeros(n_evecs, number_points, 2, k)
    return dummy.to(device)

def preprocess_image(img_path, target_size=512):
    img = cv2.imread(img_path, 0) 
    if img is None: return None, None
    
    h, w = img.shape
    
    # 暴力拉伸 (匹配训练)
    img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
    # 伪彩色
    img_3c = np.stack((img_resized,)*3, axis=-1)
    
    img_tensor = torch.from_numpy(img_3c).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return img_tensor.to(device), (h, w)

def postprocess_mask(pred_mask, original_hw):
    mask = pred_mask.squeeze().cpu().numpy().astype(np.uint8)
    h, w = original_hw
    # 还原尺寸
    mask_final = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask_final

def inspect_checkpoint(path):
    """
    智能分析 Checkpoint，提取网络结构参数 (修复版)
    """
    print(f"正在分析权重文件: {path} ...")
    checkpoint = torch.load(path, map_location='cpu')
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    
    # 1. 自动检测 K
    if 'extrator_classification.fc.weight' in state_dict:
        detected_k = state_dict['extrator_classification.fc.weight'].shape[0]
        print(f" -> 检测到训练时的 Cluster K = {detected_k}")
    else:
        print(" -> 警告: 无法自动检测 K，使用默认值。")
        detected_k = CONFIG["force_k"]

    # 2. 自动检测 n_evecs
    # 筛选出所有属于 shapenet_tail 的权重键
    tail_keys = [k for k in state_dict.keys() if 'shapenet._model.shapenet_tail' in k and '.weight' in k]
    
    detected_n_evecs = 35 # 默认兜底值
    
    if tail_keys:
        # --- 修复逻辑开始 ---
        # 只保留那些倒数第二段是数字的键 (例如 .4.weight)，过滤掉 ._conv.weight 这种怪异命名
        valid_keys = []
        for k in tail_keys:
            parts = k.split('.')
            # 检查倒数第二部分是否为纯数字
            if len(parts) >= 2 and parts[-2].isdigit():
                valid_keys.append(k)
        
        if valid_keys:
            # 按层索引排序，取最后一个 (即最后一层输出层)
            last_layer_key = sorted(valid_keys, key=lambda x: int(x.split('.')[-2]))[-1]
            out_channels = state_dict[last_layer_key].shape[0]
            detected_n_evecs = out_channels - 4
            print(f" -> 检测到训练时的 n_evecs = {detected_n_evecs} (Output={out_channels}, Layer={last_layer_key})")
        else:
            print(" -> 警告: 未找到标准的数字索引层，无法自动检测 n_evecs，将使用默认值 35。")
        # --- 修复逻辑结束 ---
    else:
        print(" -> 警告: 没找到 shapenet_tail 相关权重，使用默认值 35。")

    return state_dict, detected_k, detected_n_evecs

def main():
    # 1. 智能分析权重
    state_dict, auto_k, auto_n_evecs = inspect_checkpoint(CONFIG["checkpoint_path"])
    
    print(f"正在初始化模型 (K={auto_k}, n_evecs={auto_n_evecs})...")
    
    # 2. 生成占位先验
    dummy_prior = get_dummy_shape_prior(auto_k, auto_n_evecs, CONFIG["number_points"])
    
    # 3. 初始化模型
    net = SPGNet(
        in_channels=CONFIG["in_channels"], 
        n_classes=2, 
        img_size=CONFIG["target_size"], 
        shape_nclasses=auto_k,         
        n_evecs=auto_n_evecs,          
        shape_prior=dummy_prior,     
        number_point=CONFIG["number_points"]
    )
    
    # 4. 加载权重
    try:
        net.load_state_dict(state_dict)
        print("权重加载成功！")
    except RuntimeError as e:
        print("\n!!! 权重加载失败 !!!")
        print("请检查下方的报错信息：")
        raise e

    net.to(device)
    net.eval()
    
    # 5. 推理
    os.makedirs(CONFIG["output_mask_dir"], exist_ok=True)
    img_files = glob(os.path.join(CONFIG["input_img_dir"], "*.png"))
    print(f"开始推理 {len(img_files)} 张图片...")
    
    with torch.no_grad():
        for img_path in tqdm(img_files):
            basename = os.path.basename(img_path)
            
            img_tensor, orig_hw = preprocess_image(img_path, target_size=CONFIG["target_size"])
            if img_tensor is None: continue
            
            _, _, _, segmap = net(img_tensor)
            pred_prob = F.softmax(segmap, dim=1)
            pred_mask = torch.argmax(pred_prob, dim=1)
            
            final_mask = postprocess_mask(pred_mask, orig_hw)
            
            cv2.imwrite(os.path.join(CONFIG["output_mask_dir"], basename), final_mask * 255)

    print(f"推理完成！结果已保存至: {CONFIG['output_mask_dir']}")

if __name__ == "__main__":
    main()