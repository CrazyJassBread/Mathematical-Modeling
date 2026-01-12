# PCA 特征脸
> 独宇涵 231880151

## PCA 方法
PCA 可以对数据进行降维处理，计算流程如下所示
- 标准化处理：$x_{std} = \frac{x - \mu}{\sigma}$
- 计算协方差矩阵：$Cov(X) = \frac{1}{n-1}X^TX$
- 计算协方差矩阵的特征值和特征向量
- 选择前 k 个最大的特征值对应的特征向量，组成投影矩阵 W
- 将数据投影到新的空间：$Y = XW$

## 实验内容
数据集中的图像像素为 60 x 43，每张图像可以表示为一个 2580 维的向量。数据集中共有 700 张人脸图像，因此数据矩阵 X 的形状为 (700, 2580)

由于数据本身的维度只有 2580 维，并不算高维数据，所以可以直接使用 $X^T X$ 计算协方差矩阵，最终的协方差矩阵形状为 (2580, 2580)

对数据进行中心化处理的 PCA 结果：
![中心化](image.png)
未中心化的 PCA 结果：
![未中心化](image-1.png)

对与未中心化的 PCA 结果，一个有趣的发现就是因为没有减去均值，所以第一个特征脸就是数据的平均脸
![平均脸](image-2.png)

而重构过程可以用如下的公式表示
$$X_{reconstructed} = YW^T + \mu$$

## 重构结果
![重构结果](image-3.png)

## 代码
```python
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import torch

Path = 'faces_data.mat'
data = sio.loadmat(Path)
faces = data['faces']
print(faces.shape) # (2580, 700)
faces =faces.T

def PCA(A, K, centered = True):
    X = A.clone().float()
    if centered:
        X = X - torch.mean(X, dim = 0)

    cov = torch.mm(X.T, X) / (X.shape[0] - 1)
    print(cov.shape)  # (2580, 2580)
    values, vectors = torch.linalg.eigh(cov)
    sorted_indices = torch.argsort(values, descending = True)
    values = values[sorted_indices]
    vectors = vectors[:,sorted_indices]
    P_components = vectors[:,:K]
    X_pca = torch.mm(X, P_components)
    return X_pca, P_components, values[:K]

faces_tensor = torch.tensor(faces, dtype = torch.float32)
faces_pca, P_components, values= PCA(faces_tensor, 54, centered = True)
faces_pca_no_center, P_components_no_center, values_no_center= PCA(faces_tensor, 54, centered = False)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    eigenface = P_components[:, i].reshape(43, 60).detach().numpy()
    ax.imshow(eigenface.T, cmap='gray')
    ax.axis('off')
    ax.set_title(f'Eigenface(centered){i+1}')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    eigenface = P_components_no_center[:, i].reshape(43, 60).detach().numpy()
    ax.imshow(eigenface.T, cmap='gray')
    ax.axis('off')
    ax.set_title(f'Eigenface(not centered){i+1}')
plt.tight_layout()
plt.show()

def reconstruct_faces(X_mean, X_pca, P_components, num_components,centered = True):
    if centered:
        mean = X_mean
    else:
        mean = torch.zeros_like(X_mean)
    P_selected = P_components[:, :num_components]
    X_reconstructed = torch.mm(X_pca[:, :num_components], P_selected.T) + mean
    return X_reconstructed

faces_mean = torch.mean(faces_tensor, dim=0)
plt.imshow(faces_mean.reshape(43, 60).T.detach().numpy(), cmap='gray')
plt.title('Mean Face')
plt.axis('off')
plt.show()
faces_reconstructed_7_centered = reconstruct_faces(faces_mean, faces_pca, P_components, 7)
faces_reconstructed_54_centered = reconstruct_faces(faces_mean, faces_pca, P_components, 54)

faces_reconstructed_7_no_center = reconstruct_faces(faces_mean, faces_pca_no_center, P_components_no_center, 7, centered = False)
faces_reconstructed_54_no_center = reconstruct_faces(faces_mean, faces_pca_no_center, P_components_no_center, 54, centered = False)

fig, axes = plt.subplots(2, 2, figsize = (10, 10))
axes[0, 0].imshow(faces_reconstructed_7_centered[0].reshape(43, 60).T.detach().numpy(), cmap='gray')
axes[0, 0].set_title('Reconstructed with 7 PCs (Centered)')
axes[0, 0].axis('off')
axes[0, 1].imshow(faces_reconstructed_54_centered[0].reshape(43, 60).T.detach().numpy(), cmap='gray')
axes[0, 1].set_title('Reconstructed with 54 PCs (Centered)')
axes[0, 1].axis('off')
axes[1, 0].imshow(faces_reconstructed_7_no_center[0].reshape(43, 60).T.detach().numpy(), cmap='gray')
axes[1, 0].set_title('Reconstructed with 7 PCs (No Center)')
axes[1, 0].axis('off')
axes[1, 1].imshow(faces_reconstructed_54_no_center[0].reshape(43, 60).T.detach().numpy(), cmap='gray')
axes[1, 1].set_title('Reconstructed with 54 PCs (No Center)')
axes[1, 1].axis('off')
plt.tight_layout()
plt.show()
```