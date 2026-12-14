"""
Self-contained PyTorch Training Pipeline for NeuroCraft's Custom Neural Networks:
1. `VoxelChunkVQVAE` + `PromptConditionedChunkPrior` (learns to compress & synthesize `32x32x32` PBR voxel chunks from UTF-8 prompts).
2. `WorldDirectorTransformer` (learns to predict live world directives & 3D target offsets from player telemetry sequences).

Usage:
    python3 ai_core/train.py --steps 200 --device cuda   # or --device cpu
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.models.voxel_vqvae3d import (
    TORCH_AVAILABLE,
    PromptConditionedChunkPrior,
    VoxelChunkVQVAE,
)
from ai_core.models.world_director import DIRECTIVE_CLASSES, WorldDirectorTransformer
from ai_core.world_synth import CHUNK_AXIS, WorldSynthesizer

TRAINING_PROMPTS = [
    "ГТА 6 неоновый город у океана закат спорткары пляж",
    "GTA 6 Vice City neon skyscrapers coastal highway night",
    "Марс колония купол красная пустыня низкая гравитация",
    "Средневековый замок цитадель туман башни",
]


def encode_prompt_bytes(text: str, max_len: int = 128) -> list[int]:
    raw = list(text.encode("utf-8")[:max_len])
    if len(raw) < max_len:
        raw.extend([0] * (max_len - len(raw)))
    return raw


def run_training(steps: int, batch_size: int, device_name: str, out_dir: Path) -> None:
    if not TORCH_AVAILABLE:
        print(
            "[train.py] PyTorch не установлен в текущем окружении. "
            "Установите `pip install torch` для запуска обучения весов.",
            file=sys.stderr,
        )
        sys.exit(1)

    import torch
    import torch.nn.functional as F

    device = torch.device(device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[NeuroCraft Train] Device: {device} | Steps: {steps} | Batch: {batch_size}")

    synth = WorldSynthesizer()
    vqvae = VoxelChunkVQVAE(num_block_types=32, embed_dim=24, hidden_dim=48, num_codes=256).to(device)
    prior = PromptConditionedChunkPrior(d_model=96, n_heads=4, n_layers=3, num_codes=256).to(device)
    director = WorldDirectorTransformer(d_model=96, n_heads=4, n_layers=3).to(device)

    opt_world = torch.optim.AdamW(
        list(vqvae.parameters()) + list(prior.parameters()), lr=3e-4, weight_decay=1e-4
    )
    opt_director = torch.optim.AdamW(director.parameters(), lr=3e-4, weight_decay=1e-4)

    for step in range(1, steps + 1):
        # --- 1. Sample 32x32x32 Voxel Chunk Batch ---
        chunk_tensors = []
        prompt_tensors = []
        coord_tensors = []

        for _ in range(batch_size):
            prompt = random.choice(TRAINING_PROMPTS)
            seed = random.randint(1, 100_000)
            session, _ = synth.init_world("train_world", prompt, seed)
            cx = random.randint(-1, 2)
            cy = random.randint(0, 2)
            cz = random.randint(-1, 1)
            voxels = synth.generate_chunk(session, cx, cy, cz)
            t_chunk = torch.tensor(voxels, dtype=torch.long).view(CHUNK_AXIS, CHUNK_AXIS, CHUNK_AXIS)
            chunk_tensors.append(t_chunk)
            prompt_tensors.append(torch.tensor(encode_prompt_bytes(prompt), dtype=torch.long))
            coord_tensors.append(torch.tensor([float(cx), float(cy), float(cz)], dtype=torch.float32))

        batch_chunks = torch.stack(chunk_tensors).to(device)  # (B, 32, 32, 32)
        batch_prompts = torch.stack(prompt_tensors).to(device)  # (B, 128)
        batch_coords = torch.stack(coord_tensors).to(device)  # (B, 3)

        logits, vq_loss = vqvae(batch_chunks)
        recon_loss = F.cross_entropy(logits, batch_chunks)

        with torch.no_grad():
            emb = vqvae.block_embed(batch_chunks).permute(0, 4, 1, 2, 3).contiguous()
            _, _, target_codes = vqvae.vq(vqvae.encoder(emb))  # (B, 8, 8, 8)

        prior_logits = prior(batch_prompts, batch_coords)  # (B, 8, 8, 8, num_codes)
        prior_loss = F.cross_entropy(
            prior_logits.permute(0, 4, 1, 2, 3).contiguous(), target_codes
        )

        total_world_loss = recon_loss + vq_loss + 0.5 * prior_loss
        opt_world.zero_grad()
        total_world_loss.backward()
        opt_world.step()

        # --- 2. Train Causal World-Director Transformer on Synthetic Player Action Sequences ---
        seq_len = 16
        ev_ids = torch.randint(0, 6, (batch_size, seq_len), device=device)
        telemetry = torch.randn(batch_size, seq_len, 10, device=device)
        # Supervision rule: breaking blocks (event 1) -> spawn_vehicle (1) / erect_structure (4)
        target_dir = torch.where(
            ev_ids == 1,
            torch.ones_like(ev_ids),
            torch.where(ev_ids == 2, torch.full_like(ev_ids, 4), torch.zeros_like(ev_ids)),
        )
        out = director(ev_ids, telemetry)
        dir_loss = F.cross_entropy(
            out["directive_logits"].view(-1, len(DIRECTIVE_CLASSES)), target_dir.view(-1)
        )
        opt_director.zero_grad()
        dir_loss.backward()
        opt_director.step()

        if step == 1 or step % 10 == 0 or step == steps:
            print(
                f"Step {step:04d}/{steps:04d} | "
                f"3D-VQVAE Recon: {recon_loss.item():.4f} | "
                f"Prior: {prior_loss.item():.4f} | "
                f"Director CE: {dir_loss.item():.4f}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(vqvae.state_dict(), out_dir / "vqvae3d.pt")
    torch.save(prior.state_dict(), out_dir / "prior3d.pt")
    torch.save(director.state_dict(), out_dir / "director.pt")
    print(f"[NeuroCraft Train] Saved checkpoints to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
    )
    args = parser.parse_args()
    run_training(args.steps, args.batch_size, args.device, args.out_dir)
