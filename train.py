from cifar100 import get_cifar100_loaders
from model import DiT
from RF import RFTrainer


def main():
    train_loader, _ = get_cifar100_loaders(batch_size=128, num_workers=4)
    model = DiT(patch_size=2, dim=384, depth=12, num_heads=6, num_classes=100)
    trainer = RFTrainer(model, train_loader, lr=1e-4, device="npu")
    trainer.train(epochs=200, sample_every=20)


if __name__ == "__main__":
    main()
