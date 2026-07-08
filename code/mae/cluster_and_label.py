import os
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import entropy
from tqdm import tqdm
from model import MaskedConvAE

# ===================== 全局配置 =====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LATENT_DIM = 32
CANDIDATE_K = [2, 3, 4]  # 候选每心跳周期峰值数

# 自动定位项目路径，兼容不同运行位置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '../..'))
PEAK_DATASET_ROOT = os.path.join(BASE_DIR, "data", "processed", "peak_dataset")
PSEUDO_LABEL_ROOT = os.path.join(BASE_DIR, "data", "processed", "pseudo_labels")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mae", "mae_pretrained_v1.pth")
# 原始BCG路径，用于计算振幅判定主峰
BCG_SEG_DIR = os.path.join(BASE_DIR, "data", "processed", "npy_segments")


def extract_all_latents(windows_dir, model_path):
    """用训练好的MAE编码器提取所有峰值的隐向量，新增特征标准化"""
    if not os.path.isdir(windows_dir):
        raise FileNotFoundError(f"窗口数据目录不存在，请检查路径: {windows_dir}")

    model = MaskedConvAE(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    all_latents = []
    all_windows = []  # 保存原始窗口，用于后续振幅计算
    file_list = sorted([f for f in os.listdir(windows_dir) if f.endswith('.npy')])
    
    with torch.no_grad():
        for file in tqdm(file_list, desc='提取隐向量'):
            windows = np.load(os.path.join(windows_dir, file))
            all_windows.append(windows)
            if len(windows) == 0:
                all_latents.append(np.array([]))
                continue
            windows_tensor = torch.from_numpy(windows[:, np.newaxis, :].astype(np.float32)).to(DEVICE)
            latent = model.encoder(windows_tensor).cpu().numpy()
            all_latents.append(latent)
    
    return file_list, all_latents, all_windows


def compute_periodicity_score(labels, k):
    """
    【修复】计算周期性得分，用平均熵衡量，熵越小周期性越强
    新增相位偏移对齐：尝试k种起始位置，取最优得分
    """
    best_avg_entropy = float('inf')
    
    # 遍历所有可能的相位偏移
    for offset in range(k):
        shifted_labels = labels[offset:]
        num_groups = len(shifted_labels) // k
        if num_groups == 0:
            continue
        
        labels_clip = shifted_labels[:num_groups * k].reshape(num_groups, k)
        
        # 统计每个位置的类别频率
        pos_entropies = []
        for pos in range(k):
            counts = np.bincount(labels_clip[:, pos], minlength=k)
            if counts.sum() == 0:
                pos_entropies.append(np.log(k))  # 均匀分布最大熵
                continue
            freq = counts / counts.sum()
            pos_entropies.append(entropy(freq))
        
        avg_entropy = np.mean(pos_entropies)
        if avg_entropy < best_avg_entropy:
            best_avg_entropy = avg_entropy
    
    return best_avg_entropy


def find_best_k(all_latents):
    """【修复】用平均熵选出最优k值，熵越小周期性越强"""
    train_latents = np.concatenate([lat for lat in all_latents if len(lat) > 0], axis=0)
    
    # 特征标准化
    scaler = StandardScaler()
    train_latents_scaled = scaler.fit_transform(train_latents)
    
    entropy_results = {}
    for k in CANDIDATE_K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(train_latents_scaled)
        avg_entropy = compute_periodicity_score(labels, k)
        entropy_results[k] = avg_entropy
        print(f"k={k} 时，平均位置熵 = {avg_entropy:.6f}")
    
    best_k = min(entropy_results, key=entropy_results.get)
    print(f"\n最优k值: {best_k}，对应周期性最强（平均熵最小）")
    return best_k, scaler


def train_kmeans(all_latents, best_k, scaler):
    """在训练集上训练全局KMeans模型，复用标准化器"""
    train_latents = np.concatenate([lat for lat in all_latents if len(lat) > 0], axis=0)
    train_latents_scaled = scaler.transform(train_latents)
    
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    kmeans.fit(train_latents_scaled)
    
    # 输出每个类别的样本量，初步校验分布
    unique, counts = np.unique(kmeans.labels_, return_counts=True)
    print("\n训练集各类别样本量：")
    for cls, cnt in zip(unique, counts):
        print(f"  类别 {cls}: {cnt} 个")
    return kmeans


def find_main_peak_class(file_list, all_latents, all_windows, kmeans, scaler):
    """
    【新增】根据生理先验判定主峰类别：平均振幅最高的类别为主峰
    振幅计算：取窗口最大值（峰值点振幅）
    """
    all_amplitudes = []
    all_labels = []
    
    for windows, latents in zip(all_windows, all_latents):
        if len(windows) == 0:
            continue
        # 计算每个峰值窗口的最大振幅
        amps = np.max(windows, axis=1)
        all_amplitudes.extend(amps)
        
        # 预测类别
        latents_scaled = scaler.transform(latents)
        labels = kmeans.predict(latents_scaled)
        all_labels.extend(labels)
    
    all_amplitudes = np.array(all_amplitudes)
    all_labels = np.array(all_labels)
    
    # 计算每个类别的平均振幅
    class_avg_amp = {}
    for cls in range(kmeans.n_clusters):
        mask = all_labels == cls
        if mask.sum() > 0:
            class_avg_amp[cls] = np.mean(all_amplitudes[mask])
            print(f"类别 {cls} 平均振幅: {class_avg_amp[cls]:.4f}")
    
    # 平均振幅最高的就是主峰
    main_class = max(class_avg_amp, key=class_avg_amp.get)
    print(f"\n判定主峰类别为: {main_class}（平均振幅最高）")
    return main_class


def generate_pseudo_labels(file_list, all_latents, kmeans, scaler, output_dir):
    """生成伪标签，复用训练好的标准化器和KMeans模型"""
    os.makedirs(output_dir, exist_ok=True)
    all_labels = []
    
    for file, latents in zip(file_list, all_latents):
        if len(latents) == 0:
            labels = np.array([])
        else:
            latents_scaled = scaler.transform(latents)
            labels = kmeans.predict(latents_scaled)
        np.save(os.path.join(output_dir, file), labels)
        all_labels.append(labels)
    
    print(f"伪标签生成完成，已保存至 {output_dir}")
    return all_labels


if __name__ == '__main__':
    # ========== 训练集处理：选k、训模型、判主峰 ==========
    train_windows_dir = os.path.join(PEAK_DATASET_ROOT, "train", "windows")
    train_file_list, train_all_latents, train_all_windows = extract_all_latents(
        windows_dir=train_windows_dir,
        model_path=MODEL_PATH
    )
    
    # 选出最优k值
    best_k, scaler = find_best_k(train_all_latents)
    
    # 训练全局KMeans模型
    kmeans_model = train_kmeans(train_all_latents, best_k, scaler)
    
    # 判定主峰类别
    main_peak_class = find_main_peak_class(
        train_file_list, train_all_latents, train_all_windows,
        kmeans_model, scaler
    )
    # 保存主峰类别编号，方便分类器读取
    np.save(os.path.join(PSEUDO_LABEL_ROOT, "main_peak_class.npy"), main_peak_class)
    
    # 生成训练集伪标签
    train_label_dir = os.path.join(PSEUDO_LABEL_ROOT, "train")
    generate_pseudo_labels(
        train_file_list, train_all_latents, kmeans_model, scaler,
        output_dir=train_label_dir
    )
    
    # ========== val / test 集：复用模型生成伪标签 ==========
    for split in ['val', 'test']:
        split_windows_dir = os.path.join(PEAK_DATASET_ROOT, split, "windows")
        split_label_dir = os.path.join(PSEUDO_LABEL_ROOT, split)
        
        split_file_list, split_all_latents, _ = extract_all_latents(
            windows_dir=split_windows_dir,
            model_path=MODEL_PATH
        )
        
        generate_pseudo_labels(
            split_file_list, split_all_latents, kmeans_model, scaler,
            output_dir=split_label_dir
        )
    
    print("\n" + "="*50)
    print("全部伪标签生成完成！")
    print(f"请将分类器评估脚本中的 MAIN_PEAK_LABEL 修改为: {main_peak_class}")
    print("="*50)