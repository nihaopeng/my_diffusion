import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm


@torch.no_grad()
def sample(model, batch_size=64, num_steps=50, num_classes=100, device="cuda"):
    """Euler sampling from Rectified Flow ODE. Uniform t steps."""
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    labels = torch.randint(0, num_classes, (batch_size,), device=device)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((batch_size,), i * dt, device=device)
        x = x + model(x, t, labels) * dt
    model.train()
    return x


class RFTrainer:
    """Rectified Flow trainer for DiT on CIFAR-100."""
    def __init__(self, model, train_loader, lr=1e-4, device="cuda"):
        self.model = model.to(device)
        self.loader = train_loader
        self.optim = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.device = device

    def train_step(self, x_0, labels):
        B = x_0.shape[0]
        x_1 = torch.randn_like(x_0)
        t = torch.rand(B, device=self.device)
        t_r = t.view(B, 1, 1, 1)

        x_t = (1 - t_r) * x_0 + t_r * x_1
        v_target = x_1 - x_0
        v_pred = self.model(x_t, t, labels)

        loss = nn.functional.mse_loss(v_pred, v_target)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        return loss.item()

    def train(self, epochs=200, sample_every=20):
        for epoch in range(epochs):
            losses = []
            pbar = tqdm(self.loader, desc=f"Epoch {epoch+1}/{epochs}")
            for x_0, labels in pbar:
                x_0, labels = x_0.to(self.device), labels.to(self.device)
                loss = self.train_step(x_0, labels)
                losses.append(loss)
                pbar.set_postfix(loss=f"{loss:.4f}")
            print(f"Epoch {epoch+1} avg loss: {sum(losses)/len(losses):.4f}")
            if (epoch + 1) % sample_every == 0:
                imgs = sample(self.model, batch_size=4, device=self.device)
                torch.save(imgs.cpu(), f"samples_epoch{epoch+1}.pt")
                torch.save(self.model.state_dict(), f"dit_epoch{epoch+1}.pt")
