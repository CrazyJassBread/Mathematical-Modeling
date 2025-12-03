import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision

class VAE(nn.Module):
    def __init__(self, original_dim, intermediate_dim, latent_dim):
        super(VAE, self).__init__()
        self.encoder_fc1 = nn.Linear(784, 256)
        self.fc_mu = nn.Linear(256, 2)
        self.fc_logvar = nn.Linear(256, 2)

        self.decoder_fc1 = nn.Linear(2, 256)
        self.decoder_fc2 = nn.Linear(256, 784)

    def encoder(self, x):
        h1 = F.relu(self.encoder_fc1(x))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        return mu, logvar

    def decoder(self, z):
        h3 = F.relu(self.decoder_fc1(z))
        recon_x = torch.sigmoid(self.decoder_fc2(h3))
        return recon_x

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        x = x.view(-1, 28*28)
        BCE = F.binary_cross_entropy(recon_x, x, reduction='sum') /x.size(0)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) /x.size(0)
        loss = BCE + KLD
        return {'loss': loss, 'BCE': BCE, 'KLD': KLD}
    
def main():
    # 超参数
    original_dim = 28 * 28        # MNIST 28x28
    intermediate_dim = 256
    latent_dim = 2                # 2 维便于可视化
    batch_size = 1000             # MNIST 60000 可以被 1000 整除
    num_epochs = 50
    learning_rate = 1e-3
    weight_decay = 0.0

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

        for imgs, labels in train_loader:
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
        n = 21
        xs = torch.linspace(-3, 3, n)
        ys = torch.linspace(-3, 3, n)
        grid_z = torch.stack(torch.meshgrid(xs, ys, indexing='ij'), dim=-1).view(-1, 2).to(device)  # [441,2]
        sample = model.decoder(grid_z).cpu().view(n * n, 1, 28, 28)

        grid_img = torchvision.utils.make_grid(sample, nrow=n, padding=0)  # 21×21 拼图
        plt.figure(figsize=(10, 10))
        plt.imshow(grid_img.permute(1, 2, 0).squeeze(), cmap='gray')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig("vae_mnist_grid_21x21.png", dpi=200)
        plt.show()

    
if __name__ == "__main__":
    main()
    