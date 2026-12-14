"""
Custom PyTorch Neural Asset Generators (from scratch):
1. `NeuralTileTextureNet`:
   - Generates `64x64` RGBA PBR textures from a UTF-8 material prompt embedding.
   - Uses `padding_mode='circular'` in every 2D convolution so synthesized textures are
     mathematically guaranteed to tile seamlessly across greedy-merged surfaces!
2. `NeuralPropMeshDeformer`:
   - Deforms a canonical 3D template mesh (`V` vertices) conditioned on a prompt latent vector,
     predicting per-vertex 3D displacement `(dx, dy, dz)`, RGB color, and `[roughness, metallic, emissive]`.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class CircularResBlock2D(nn.Module):
        """2D Residual block with circular wrap-around padding for 100% seamless texture tiling."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(min(8, channels), channels)
            self.conv1 = nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, padding_mode="circular"
            )
            self.norm2 = nn.GroupNorm(min(8, channels), channels)
            self.conv2 = nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, padding_mode="circular"
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            return x + h

    class NeuralTileTextureNet(nn.Module):
        """Synthesizes seamless `64x64` RGBA textures conditioned on byte-level prompt embeddings."""

        def __init__(self, d_prompt: int = 96, base_ch: int = 64) -> None:
            super().__init__()
            self.byte_embed = nn.Embedding(256, d_prompt)
            self.prompt_gru = nn.GRU(d_prompt, d_prompt, batch_first=True)
            self.fc_seed = nn.Linear(d_prompt, base_ch * 8 * 8)

            self.up16 = nn.Sequential(
                CircularResBlock2D(base_ch),
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(base_ch, base_ch, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
            )
            self.up32 = nn.Sequential(
                CircularResBlock2D(base_ch),
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(base_ch, base_ch // 2, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
            )
            self.up64 = nn.Sequential(
                CircularResBlock2D(base_ch // 2),
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(base_ch // 2, 32, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(32, 4, 1),
            )

        def forward(self, prompt_bytes: torch.Tensor) -> torch.Tensor:
            # prompt_bytes: (B, L) -> returns (B, 4, 64, 64) in [0, 1]
            emb = self.byte_embed(prompt_bytes)
            _, h_n = self.prompt_gru(emb)
            latent = h_n.squeeze(0)  # (B, d_prompt)
            x = self.fc_seed(latent).view(prompt_bytes.size(0), -1, 8, 8)
            x = self.up16(x)
            x = self.up32(x)
            rgba = torch.sigmoid(self.up64(x))
            return rgba

    class NeuralPropMeshDeformer(nn.Module):
        """Predicts 3D vertex deformations + PBR materials over a template mesh from a prompt."""

        def __init__(self, d_prompt: int = 96, hidden: int = 128) -> None:
            super().__init__()
            self.byte_embed = nn.Embedding(256, d_prompt)
            self.prompt_gru = nn.GRU(d_prompt, d_prompt, batch_first=True)
            self.vertex_mlp = nn.Sequential(
                nn.Linear(3 + d_prompt, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3 + 4 + 3),  # (dx,dy,dz) + RGBA + (roughness,metallic,emissive)
            )

        def forward(self, prompt_bytes: torch.Tensor, template_xyz: torch.Tensor) -> dict[str, torch.Tensor]:
            # prompt_bytes: (B, L), template_xyz: (B, V, 3)
            _, h_n = self.prompt_gru(self.byte_embed(prompt_bytes))
            cond = h_n.squeeze(0).unsqueeze(1).expand(-1, template_xyz.size(1), -1)
            out = self.vertex_mlp(torch.cat([template_xyz, cond], dim=-1))
            return {
                "pos": template_xyz + torch.tanh(out[..., :3]) * 0.65,
                "color": torch.sigmoid(out[..., 3:7]),
                "pbr": torch.sigmoid(out[..., 7:10]),
            }
