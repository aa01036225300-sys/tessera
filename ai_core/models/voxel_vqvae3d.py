"""
Custom 3D Voxel VQ-VAE + Prompt-Conditioned Latent 3D Generator (PyTorch, from scratch).

Designed specifically to match `neurocraft_engine_core`'s `32x32x32` cubic chunks:
1. `VoxelChunkVQVAE`:
   - Embeds discrete `u16` block IDs `(B, 32, 32, 32)` -> `(B, C, 32, 32, 32)`
   - Compresses `32^3 -> 16^3 -> 8^3` via 3D strided convolutions + 3D ResBlocks
   - Vector-Quantizes the `8x8x8` latent grid using a learnable codebook
   - Decodes `8^3 -> 16^3 -> 32^3` back to per-voxel block-ID logits `(B, num_blocks, 32, 32, 32)`.
2. `PromptConditionedChunkPrior`:
   - Encodes UTF-8/token prompt + Fourier 3D chunk coordinates `(cx, cy, cz)`
   - Predicts the `8x8x8` latent codebook grid via cross-attention so arbitrary multi-chunk
     structures (skyscrapers spanning vertical chunks, highways, coastlines) stay coherent.
"""

from __future__ import annotations

import math
from typing import Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # Allows running server.py even before installing PyTorch
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class ResBlock3D(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            groups = min(8, channels)
            self.norm1 = nn.GroupNorm(groups, channels)
            self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
            self.norm2 = nn.GroupNorm(groups, channels)
            self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            return x + h

    class VectorQuantizer3D(nn.Module):
        """Straight-through Vector Quantizer over an (8, 8, 8) 3D chunk latent grid."""

        def __init__(self, num_codes: int = 512, code_dim: int = 64, beta: float = 0.25) -> None:
            super().__init__()
            self.num_codes = num_codes
            self.code_dim = code_dim
            self.beta = beta
            self.codebook = nn.Embedding(num_codes, code_dim)
            nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

        def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # z_e: (B, C, 8, 8, 8)
            b, c, d, h, w = z_e.shape
            flat = z_e.permute(0, 2, 3, 4, 1).contiguous().view(-1, c)  # (N, C)

            dists = (
                flat.pow(2).sum(dim=1, keepdim=True)
                - 2.0 * flat @ self.codebook.weight.t()
                + self.codebook.weight.pow(2).sum(dim=1, keepdim=True).t()
            )
            indices = torch.argmin(dists, dim=1)  # (N,)
            z_q = self.codebook(indices).view(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()

            codebook_loss = F.mse_loss(z_q, z_e.detach())
            commit_loss = F.mse_loss(z_e, z_q.detach())
            vq_loss = codebook_loss + self.beta * commit_loss

            # Straight-through gradient estimator
            z_q_st = z_e + (z_q - z_e).detach()
            return z_q_st, vq_loss, indices.view(b, d, h, w)

    class VoxelChunkVQVAE(nn.Module):
        """Autoencodes `32x32x32` discrete voxel chunks into an `8x8x8` discrete 3D latent grid."""

        def __init__(
            self,
            num_block_types: int = 64,
            embed_dim: int = 32,
            hidden_dim: int = 64,
            num_codes: int = 512,
        ) -> None:
            super().__init__()
            self.num_block_types = num_block_types
            self.block_embed = nn.Embedding(num_block_types, embed_dim)

            # Encoder: 32^3 -> 16^3 -> 8^3
            self.encoder = nn.Sequential(
                nn.Conv3d(embed_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
                ResBlock3D(hidden_dim),
                nn.Conv3d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
                ResBlock3D(hidden_dim),
            )
            self.vq = VectorQuantizer3D(num_codes=num_codes, code_dim=hidden_dim)

            # Decoder: 8^3 -> 16^3 -> 32^3
            self.decoder = nn.Sequential(
                ResBlock3D(hidden_dim),
                nn.ConvTranspose3d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                ResBlock3D(hidden_dim),
                nn.ConvTranspose3d(hidden_dim, embed_dim, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv3d(embed_dim, num_block_types, kernel_size=1),
            )

        def forward(self, chunk_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # chunk_ids: (B, 32, 32, 32) long tensor in (Y, Z, X) engine memory order
            x = self.block_embed(chunk_ids).permute(0, 4, 1, 2, 3).contiguous()
            z_e = self.encoder(x)
            z_q, vq_loss, _ = self.vq(z_e)
            logits = self.decoder(z_q)  # (B, num_block_types, 32, 32, 32)
            return logits, vq_loss

        @torch.no_grad()
        def decode_code_grid(self, code_indices: torch.Tensor) -> torch.Tensor:
            # code_indices: (B, 8, 8, 8) -> predicted block IDs (B, 32, 32, 32)
            z_q = self.vq.codebook(code_indices).permute(0, 4, 1, 2, 3).contiguous()
            logits = self.decoder(z_q)
            return torch.argmax(logits, dim=1)

    class PromptConditionedChunkPrior(nn.Module):
        """
        Generates the `8x8x8` VQ codebook indices conditioned on:
        - byte-level UTF-8 prompt tokens (supports Russian & English without external tokenizers!)
        - 3D Fourier features of cubic chunk coordinates `(cx, cy, cz)`.
        """

        def __init__(
            self,
            vocab_size: int = 256,
            d_model: int = 128,
            n_heads: int = 4,
            n_layers: int = 4,
            num_codes: int = 512,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.byte_embed = nn.Embedding(vocab_size, d_model)
            self.prompt_pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                batch_first=True,
                activation="gelu",
            )
            self.prompt_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

            # 8*8*8 = 512 spatial latent queries + chunk coord projection
            self.latent_grid_embed = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)
            self.coord_mlp = nn.Sequential(
                nn.Linear(21, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )

            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                batch_first=True,
                activation="gelu",
            )
            self.cross_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
            self.to_codes = nn.Linear(d_model, num_codes)

        @staticmethod
        def fourier_coords(chunk_xyz: torch.Tensor) -> torch.Tensor:
            # chunk_xyz: (B, 3) float -> (B, 21) multi-frequency positional features
            freqs = torch.tensor([0.1, 0.25, 0.6], device=chunk_xyz.device, dtype=chunk_xyz.dtype)
            angles = chunk_xyz.unsqueeze(-1) * freqs * math.pi  # (B, 3, 3)
            flat = angles.reshape(chunk_xyz.shape[0], -1)
            return torch.cat([chunk_xyz, torch.sin(flat), torch.cos(flat)], dim=-1)

        def forward(self, prompt_bytes: torch.Tensor, chunk_xyz: torch.Tensor) -> torch.Tensor:
            # prompt_bytes: (B, L <= 256), chunk_xyz: (B, 3)
            seq_len = prompt_bytes.size(1)
            p = self.byte_embed(prompt_bytes) + self.prompt_pos[:, :seq_len, :]
            memory = self.prompt_encoder(p)

            c_feat = self.coord_mlp(self.fourier_coords(chunk_xyz)).unsqueeze(1)  # (B, 1, D)
            queries = self.latent_grid_embed.expand(prompt_bytes.size(0), -1, -1) + c_feat
            hidden = self.cross_decoder(tgt=queries, memory=memory)
            logits = self.to_codes(hidden)  # (B, 512, num_codes)
            return logits.view(prompt_bytes.size(0), 8, 8, 8, -1)
