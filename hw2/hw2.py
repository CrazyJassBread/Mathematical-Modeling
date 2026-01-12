import torch
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os

# ==========================================
# 1. 数据加载与预处理
# ==========================================
def load_data(file_path):
    """
    加载数据。如果文件不存在，生成随机模拟数据用于测试代码逻辑。
    """
    if os.path.exists(file_path):
        print(f"正在加载真实数据: {file_path}")
        mat_data = sio.loadmat(file_path)
        # 假设 mat 文件中 faces 是 2580x700 (特征x样本)
        # 转置为 700x2580 (样本x特征)，方便 PyTorch 处理
        faces = mat_data['faces']
        faces = torch.from_numpy(faces).float().t() 
    else:
        print("警告：未找到文件，正在生成模拟数据用于演示...")
        # 模拟 700 张 60x43 的人脸
        faces = torch.randn(700, 2580).float() + 128
    
    return faces

# ==========================================
# 2. 核心 PCA 实现 (基于 SVD)
# ==========================================
def run_pca(X, center=True):
    """
    输入:
        X: (N_samples, N_features) 的 Tensor
        center: 是否进行去均值处理
    输出:
        components: 特征向量 (Eigenfaces)
        mean: 均值向量
        X_centered: 中心化后的数据 (或者未中心化的原数据)
    """
    # 1. 是否减去均值
    if center:
        mean = torch.mean(X, dim=0)
        X_processed = X - mean
    else:
        mean = torch.zeros(X.shape[1])
        X_processed = X

    # 2. SVD 分解
    # X = U * S * Vh
    # full_matrices=False 类似于经济型 SVD，速度更快
    U, S, Vh = torch.linalg.svd(X_processed, full_matrices=False)
    
    # Vh 的行即为特征向量 (Eigenvectors/Eigenfaces)
    return Vh, mean, X_processed, U, S

# ==========================================
# 3. 图像重建
# ==========================================
def reconstruct_face(face_vec, mean, components, k):
    """
    使用前 k 个主成分重建人脸
    公式: X_hat = (X_centered . V_k^T) . V_k + Mean
    或者利用 SVD 结果直接计算投影
    这里使用通用投影法:
    1. 投影: weight = (face - mean) @ component.T
    2. 重建: recon = weight @ component + mean
    """
    # 取前 k 个特征向量
    top_k_components = components[:k, :]
    
    # 投影系数 (Scalar projection)
    # 注意：如果数据未中心化，mean 为 0向量
    weight = torch.matmul(face_vec - mean, top_k_components.T)
    
    # 重建
    recon_face = torch.matmul(weight, top_k_components) + mean
    return recon_face

# ==========================================
# 4. 可视化工具
# ==========================================
def plot_faces(faces, title, h=60, w=43, rows=2, cols=5):
    plt.figure(figsize=(12, 5))
    plt.suptitle(title, fontsize=16)
    for i in range(min(len(faces), rows * cols)):
        plt.subplot(rows, cols, i + 1)
        # 注意：MATLAB 数据通常是列优先填充，如果图像看着是乱的，
        # 可能需要 .reshape(w, h).T 或者 .reshape(h, w)
        # 这里默认按作业描述的 60x43 重塑
        img = faces[i].reshape(h, w).detach().numpy()
        
        # 如果图像看起来是横着的，取消下面这行的注释
        img = img.T 
        
        plt.imshow(img, cmap='gray')
        plt.axis('off')
        plt.title(f"No.{i+1}")
    plt.tight_layout()
    plt.show()

# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    # 1. 加载数据
    data_path = 'faces_data.mat'  # 请确保文件在当前目录下
    X = load_data(data_path) # Shape: [700, 2580]
    
    target_face_idx = 0  # 题目要求展示第一张人脸 (索引0)
    target_face = X[target_face_idx]

    # --- 情形 1: 数据减去均值 (标准 PCA) ---
    print("\n--- 情形 1: 数据减去均值 (Centered) ---")
    Vh_c, mean_c, _, _, _ = run_pca(X, center=True)
    
    # 1.1 可视化前 10 个特征脸
    # 特征脸就是 Vh 的前 10 行
    eigenfaces_c = Vh_c[:10]
    plot_faces(eigenfaces_c, "Top 10 Eigenfaces (Centered Data)")

    # 1.2 重建 (7维 和 54维)
    recon_7_c = reconstruct_face(target_face, mean_c, Vh_c, k=7)
    recon_54_c = reconstruct_face(target_face, mean_c, Vh_c, k=54)
    
    plot_faces([target_face, recon_7_c, recon_54_c], 
               "Reconstruction (Centered): Original vs k=7 vs k=54", 
               rows=1, cols=3)

    # --- 情形 2: 数据不减均值 ---
    print("\n--- 情形 2: 数据不减均值 (Uncentered) ---")
    Vh_u, mean_u, _, _, _ = run_pca(X, center=False)
    
    # 2.1 可视化前 10 个特征脸
    # 注意观察：第一个特征脸通常看起来像“平均脸”
    eigenfaces_u = Vh_u[:10]
    plot_faces(eigenfaces_u, "Top 10 Eigenfaces (Uncentered Data)")

    # 2.2 重建
    recon_7_u = reconstruct_face(target_face, mean_u, Vh_u, k=7)
    recon_54_u = reconstruct_face(target_face, mean_u, Vh_u, k=54)
    
    plot_faces([target_face, recon_7_u, recon_54_u], 
               "Reconstruction (Uncentered): Original vs k=7 vs k=54", 
               rows=1, cols=3)

    print("任务完成。")