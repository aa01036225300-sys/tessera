"""
From-scratch Causal World-Director Transformer (PyTorch).

Architecture (modern Llama/Gemma-inspired blocks written cleanly from scratch):
- `RMSNorm` pre-normalization
- `RotaryEmbedding` (RoPE) relative positional encoding
- `CausalSelfAttention` over multimodal player-event + world-state history tokens
- `SwiGLU` feed-forward network
- Multi-head output decoding:
  1. `directive_head`: selects real-time world mutation class
     (`NO_OP`, `SPAWN_PATROL_VEHICLE`, `SPAWN_CITIZEN_NPC`, `SHIFT_LIGHTING_MOOD`,
      `BUILD_NEON_STRUCTURE`, `TRIGGER_STORY_BEAT`)
  2. `offset_head`: predicts continuous 3D target offset `(dx, dy, dz)` relative to player
  3. `intensity_head`: predicts mutation scale / urgency `(0.0 .. 1.0)`.
"""

from __future__ import annotations

from typing import Dict, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


DIRECTIVE_CLASSES = [
    "no_op",
    "spawn_vehicle",
    "spawn_npc",
    "shift_atmosphere",
    "erect_structure",
    "story_broadcast",
]


if TORCH_AVAILABLE:

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * self.weight

    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D)
        d_half = x.shape[-1] // 2
        x1 = x[..., :d_half]
        x2 = x[..., d_half:]
        rotated = torch.cat([-x2, x1], dim=-1)
        return (x * cos) + (rotated * sin)

    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            b, t, c = x.shape
            qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # (B, H, T, hd)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            q = apply_rope(q, cos[:, :, :t, :], sin[:, :, :t, :])
            k = apply_rope(k, cos[:, :, :t, :], sin[:, :, :t, :])

            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(b, t, c)
            return self.proj(out)

    class SwiGLU(nn.Module):
        def __init__(self, d_model: int, hidden_dim: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    class DirectorBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            self.norm1 = RMSNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_heads)
            self.norm2 = RMSNorm(d_model)
            self.mlp = SwiGLU(d_model, int(d_model * 8 / 3))

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x), cos, sin)
            x = x + self.mlp(self.norm2(x))
            return x

    class WorldDirectorTransformer(nn.Module):
        """
        Real-time Neural Game Director.
        Each timestep encodes a continuous+discrete observation vector:
        - discrete `event_type` (`0=tick, 1=break, 2=place, 3=enter_chunk, 4=chat, 5=interact`)
        - continuous telemetry `[px, py, pz, vx, vy, vz, look_x, look_y, look_z, heat_level]` (10 floats)
        """

        def __init__(
            self,
            num_event_types: int = 8,
            telemetry_dim: int = 10,
            d_model: int = 128,
            n_heads: int = 4,
            n_layers: int = 4,
            max_seq_len: int = 256,
        ) -> None:
            super().__init__()
            self.max_seq_len = max_seq_len
            self.event_embed = nn.Embedding(num_event_types, d_model)
            self.telemetry_proj = nn.Sequential(
                nn.Linear(telemetry_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )

            self.blocks = nn.ModuleList([DirectorBlock(d_model, n_heads) for _ in range(n_layers)])
            self.final_norm = RMSNorm(d_model)

            self.directive_head = nn.Linear(d_model, len(DIRECTIVE_CLASSES))
            self.offset_head = nn.Linear(d_model, 3)
            self.intensity_head = nn.Linear(d_model, 1)

            head_dim = d_model // n_heads
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
            t = torch.arange(max_seq_len).float()
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(0).unsqueeze(0)  # (1, 1, T, hd)
            self.register_buffer("rope_cos", emb.cos(), persistent=False)
            self.register_buffer("rope_sin", emb.sin(), persistent=False)

        def forward(
            self, event_ids: torch.Tensor, telemetry: torch.Tensor
        ) -> Dict[str, torch.Tensor]:
            # event_ids: (B, T), telemetry: (B, T, 10)
            x = self.event_embed(event_ids) + self.telemetry_proj(telemetry)
            for blk in self.blocks:
                x = blk(x, self.rope_cos, self.rope_sin)
            h = self.final_norm(x)
            return {
                "directive_logits": self.directive_head(h),
                "target_offset": torch.tanh(self.offset_head(h)) * 24.0,
                "intensity": torch.sigmoid(self.intensity_head(h)),
            }
