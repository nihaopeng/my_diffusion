import torch
import torchvision
from torchvision.utils import save_image
from model import DiT


@torch.no_grad()
def generate(model, labels, num_steps=50, device="npu"):
    """Euler sampling. Non-uniform schedule: large step early, fine step late."""
    B = len(labels)
    x = torch.randn(B, 3, 32, 32, device=device)
    # t = s^2, ds uniform: large dt near t=0 (skip noise), fine dt near t=1 (details)
    s_prev = 0.0
    for i in range(1, num_steps + 1):
        s = i / num_steps
        t = s ** 2
        t_prev = s_prev ** 2
        dt = t - t_prev
        x = x + model(x, torch.full((B,), t, device=device), labels) * dt
        s_prev = s
    # denormalize
    mean = torch.tensor([0.5071, 0.4867, 0.4408], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761], device=device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def main():
    device = "npu" if torch.npu.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    model = DiT(patch_size=2, dim=384, depth=12, num_heads=6, num_classes=100).to(device)
    model.load_state_dict(torch.load("dit_epoch200.pt", map_location=device))
    model.eval()

    class_names = torchvision.datasets.CIFAR100(root="./data", download=True).classes

    for i, name in enumerate(class_names):
        label = torch.tensor([i], device=device)
        img = generate(model, label, num_steps=50, device=device)
        save_image(img, f"{name}.png")


if __name__ == "__main__":
    main()
