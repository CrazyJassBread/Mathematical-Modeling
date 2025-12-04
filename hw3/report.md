# VAE手写数据集生成
> 独宇涵 231880151
## VAE
![alt text](/img/image.png)
变分自编码器（VAE）主要由两部构成，一个Encoder，负责将输入X映射到一个概率分布函数，一个Decoder，负责将采样得到的隐藏变量映射回原始空间。VAE与自编码器的核心区别在于，传统的自编码器只是将输入图像映射到中间的编码层，这种映射理论上可以压缩到单个一维向量上，但是这种方式存在严重的过拟合问题，在隐藏层中间进行差值计算新的生成图像并没有什么意义（对应在VAE的损失函数中只保留重构损失的结果）

为了解决过拟合问题，VAE不是简单预测一个中间向量而是输入向量符合的概率分布，并使用中间变量概率分布和标准正太分布的KL散度作为损失函数进行约束

$$\begin{align}
&Loss\ Function = BCE + KLD \\
&BCE = \sum (P(x_i)\cdot \log (P(\hat{x}_i))) \\
&KLD = \frac{1}{2} \sum(1 - \mu_i^2 - \sigma_i^2 + \log(\sigma_i^2) )
\end{align}
$$

## 实验结果
![alt text](img/BCE_KLD_result.png)

## 代码
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision
import numpy as np
```
```python
class Encoder(nn.Module):
    def __init__(self, original_dim, intermediate_dim, latent_dim):
        super(Encoder, self).__init__()
        self.fc1 = nn.Linear(original_dim, intermediate_dim)
        self.fc_mu = nn.Linear(intermediate_dim, latent_dim)
        self.fc_logvar = nn.Linear(intermediate_dim, latent_dim)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
```

```python
class Decoder(nn.Module):
    def __init__(self, latent_dim, intermediate_dim, original_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, intermediate_dim)
        self.fc2 = nn.Linear(intermediate_dim, original_dim)

    def forward(self, z):
        h = F.relu(self.fc1(z))
        recon_x = torch.sigmoid(self.fc2(h))
        return recon_x
```

```python
class VAE(nn.Module):
    def __init__(self, original_dim, intermediate_dim, latent_dim):
        super(VAE, self).__init__()
        self.encoder = Encoder(original_dim, intermediate_dim, latent_dim)
        self.decoder = Decoder(latent_dim, intermediate_dim, original_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder.forward(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decoder.forward(z), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        x = x.view(-1, 28*28)
        BCE = F.binary_cross_entropy(recon_x, x, reduction='sum') /x.size(0) # 衡量重构误差
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) /x.size(0) # 衡量潜在分布与标准正态分布的差异
        loss = BCE + KLD
        return {'loss': loss, 'BCE': BCE, 'KLD': KLD}
    
    def generate(self, z):
        return self.decoder.forward(z)
        
def main():
    original_dim = 28 * 28        # MNIST 28x28
    intermediate_dim = 256
    latent_dim = 2                # 2 维便于可视化
    batch_size = 1000             # MNIST 60000 可以被 1000 整除
    num_epochs = 50
    learning_rate = 0.01
    weight_decay = 1e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 数据集：MNIST
    transform = transforms.ToTensor()  # 输出 [0,1]
    train_dataset = datasets.MNIST(root="./data",
                                   train=True,
                                   transform=transform,
                                   download=True)
    
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)

    model = VAE(original_dim, intermediate_dim, latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=learning_rate,
                                  weight_decay=weight_decay)

    model.train()
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        num_samples = 0

        for imgs, _ in train_loader:
            imgs = imgs.to(device)

            optimizer.zero_grad()
            recon_batch, mu, logvar = model(imgs)
            loss = model.loss_function(recon_batch, imgs, mu, logvar)['loss']
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            epoch_loss += loss.item() * bs
            num_samples += bs
        avg_epoch_loss = epoch_loss / num_samples
        print(f"Epoch [{epoch}/{num_epochs}], Loss: {avg_epoch_loss:.4f}")
    
    model.eval()

    with torch.no_grad():
        n = 11
        grid_x = torch.linspace(-3, 3, n)
        grid_y = torch.linspace(-3, 3, n)

        figure = np.zeros((28 * n, 28 * n), dtype=np.float32)
        for i, yi in enumerate(grid_y):
            for j, xi in enumerate(grid_x):
                z = torch.tensor([[xi.item(), yi.item()]], dtype=torch.float32, device=device)
                x_decoded = model.generate(z)
                digit = x_decoded[0].cpu().numpy().reshape(28, 28)
                digit = np.clip(digit, 0.0, 1.0)

                row_start = i * 28
                row_end = row_start + 28
                col_start = j * 28
                col_end = col_start + 28
                figure[row_start:row_end, col_start:col_end] = digit

        plt.figure(figsize=(8, 8))
        plt.imshow(figure, cmap="gray")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("BCE_KLD_result.png", dpi=200)
        plt.show()
        
    
if __name__ == "__main__":
    main()
```