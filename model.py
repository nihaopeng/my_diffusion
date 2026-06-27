import torch
import torch.nn as nn
import math


class PatchEmbed(nn.Module):
    """Split image into patches and embed."""
    def __init__(self, patch_size=2, in_c=3, dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_c, dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (32 // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)                     # (B, dim, H', W')
        return x.flatten(2).transpose(1, 2)  # (B, num_patches, dim)


class TimestepEmbed(nn.Module):
    """Sinusoidal timestep embedding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.unsqueeze(1) * freq.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class AdaLN(nn.Module):
    """Adaptive LayerNorm with shift/scale/gate modulated by conditioning."""
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * dim))

    def forward(self, x, c):
        shift, scale, gate = self.linear(c).chunk(3, dim=-1)
        x = self.ln(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return x * gate.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT transformer block with AdaLN and feed-forward."""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, cond_dim=256):
        super().__init__()
        self.norm1 = AdaLN(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = AdaLN(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x, c):
        x = x + self.attn(self.norm1(x, c), self.norm1(x, c), self.norm1(x, c))[0]
        x = x + self.mlp(self.norm2(x, c))
        return x


class DiT(nn.Module):
    """Diffusion Transformer for CIFAR-100 (32x32 images)."""
    def __init__(self, patch_size=2, in_c=3, dim=384, depth=12, num_heads=6,
                 mlp_ratio=4.0, num_classes=100):
        super().__init__()
        self.patch_embed = PatchEmbed(patch_size, in_c, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, dim))

        self.time_embed = nn.Sequential(
            TimestepEmbed(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.label_embed = nn.Embedding(num_classes, dim)

        self.blocks = nn.ModuleList([
            DiTBlock(dim, num_heads, mlp_ratio, dim) for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, patch_size * patch_size * in_c)

        self.patch_size = patch_size
        self.in_c = in_c
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.constant_(self.head.weight, 0)
        nn.init.constant_(self.head.bias, 0)
        # AdaLN zero-init
        for block in self.blocks:
            nn.init.constant_(block.norm2.linear[-1].weight, 0)
            nn.init.constant_(block.norm2.linear[-1].bias, 0)

    def unpatchify(self, x):
        # x: (B, num_patches, patch_size*patch_size*in_c) — excluding cls token
        B = x.shape[0]
        h = w = int(self.patch_embed.num_patches ** 0.5)
        p = self.patch_size
        x = x.reshape(B, h, w, p, p, self.in_c)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_c, h * p, w * p)
        return x

    def forward(self, x, t, labels):
        # x: (B, C, H, W), t: (B,) in [0,1], labels: (B,)
        x = self.patch_embed(x)

        # prepend cls token
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed

        c = self.time_embed(t) + self.label_embed(labels)

        for block in self.blocks:
            x = block(x, c)

        x = self.final_norm(x)
        x = x[:, 1:]  # drop cls token
        return self.unpatchify(self.head(x))
