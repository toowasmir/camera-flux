# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-stage transformer denoiser, constraint guidance and DDIM sampling.

Changed for camera-flux: merged from model/backbone.py, twostage_denoiser.py, cfg.py, diffusion.py and
kimodo_model.py. The text is always empty (a zero embedding, as Kimodo itself uses for an empty text),
all sequences of a batch have the same length, and the text weight of the guidance is 0, so its pass
is not run. The settings of Kimodo-SOMA-RP-v1.2 are fixed here instead of coming from config.yaml.
"""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .motion_rep import MotionRep

LATENT, FEED_FORWARD, LAYERS, HEADS = 1024, 2048, 16, 8
TEXT_TOKENS, TEXT_DIM = 50, 4096
BASE_STEPS = 1000


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.pow(10000.0, -torch.arange(0, d_model, 2).float() / d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]


class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim: int, sequence_pos_encoder: PositionalEncoding):
        super().__init__()
        self.sequence_pos_encoder = sequence_pos_encoder
        self.time_embed = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(self.sequence_pos_encoder.pe.transpose(0, 1)[timesteps])


class TransformerEncoderBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.embed_text = nn.Linear(TEXT_DIM, LATENT)
        self.sequence_pos_encoder = PositionalEncoding(LATENT)
        self.embed_timestep = TimestepEmbedder(LATENT, self.sequence_pos_encoder)
        self.input_linear = nn.Linear(input_dim, LATENT)
        self.output_linear = nn.Linear(LATENT, output_dim)
        self.linear_first_heading_angle = nn.Linear(2, LATENT)
        layer = nn.TransformerEncoderLayer(LATENT, HEADS, FEED_FORWARD, dropout=0.0, activation="gelu",
                                           batch_first=True)
        self.seqTransEncoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)

    def forward(self, x, timesteps, first_heading_angle):
        x = self.input_linear(x)
        batch = len(x)
        text = self.embed_text(x.new_zeros(batch, TEXT_TOKENS, TEXT_DIM))
        heading = torch.stack([torch.cos(first_heading_angle), torch.sin(first_heading_angle)], -1)
        prefix = torch.cat((text, self.embed_timestep(timesteps),
                            self.linear_first_heading_angle(heading)[:, None]), 1)
        sequence = self.sequence_pos_encoder(torch.cat((prefix, x), 1))
        padding = torch.zeros(sequence.shape[:2], dtype=torch.bool, device=x.device)
        output = self.seqTransEncoder(sequence, src_key_padding_mask=padding)
        return self.output_linear(output[:, prefix.shape[1]:])


class TwostageDenoiser(nn.Module):
    """First predicts the global root features, then the body features given the local root."""

    def __init__(self, motion_rep: MotionRep):
        super().__init__()
        self.motion_rep = motion_rep
        dim, root = motion_rep.dim, motion_rep.root_dim
        self.root_model = TransformerEncoderBlock(2 * dim, root)
        self.body_model = TransformerEncoderBlock(dim - root + motion_rep.local_root_dim + dim, dim - root)

    def forward(self, x, timesteps, first_heading_angle, motion_mask, observed_motion):
        x = x * (1 - motion_mask) + observed_motion * motion_mask
        root = self.root_model(torch.cat([x, motion_mask], -1), timesteps, first_heading_angle)
        local_root = self.motion_rep.global_root_to_local_root(root)
        body_input = torch.cat([local_root, x[..., self.motion_rep.root_dim:], motion_mask], -1)
        body = self.body_model(body_input, timesteps, first_heading_angle)
        return torch.cat([root, body], -1)


class Diffusion:
    """Cosine schedule, subsampled to the denoising steps. Deterministic DDIM (eta = 0)."""

    def __init__(self, steps: int, device):
        def alpha_bar(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        betas = [min(1 - alpha_bar((i + 1) / BASE_STEPS) / alpha_bar(i / BASE_STEPS), 0.999) for i in range(BASE_STEPS)]
        base = torch.cumprod(1.0 - torch.tensor(betas, dtype=torch.float), 0).to(device)
        stride = (BASE_STEPS - 1) / max(1, steps - 1)
        self.timesteps = torch.round(torch.arange(steps, device=device) * stride).long().clamp(max=BASE_STEPS - 1)
        chosen = base[self.timesteps]
        previous = torch.cat([chosen.new_ones(1), chosen[:-1]])
        betas = 1.0 - chosen / previous
        self.alphas_cumprod = torch.cumprod(1.0 - betas, 0).clamp(min=1e-9)
        self.alphas_cumprod_prev = torch.cat([chosen.new_ones(1), self.alphas_cumprod[:-1]])

    def step(self, x, clean, index: int):
        a, previous = self.alphas_cumprod[index], self.alphas_cumprod_prev[index]
        eps = (torch.rsqrt(a) * x - clean) / torch.rsqrt(a / (1.0 - a))
        return clean * torch.sqrt(previous) + torch.sqrt(1 - previous) * eps


class Kimodo(nn.Module):
    def __init__(self, stats_dir: Path):
        super().__init__()
        self.motion_rep = MotionRep(stats_dir)
        self.denoiser = TwostageDenoiser(self.motion_rep)

    @classmethod
    def load(cls, folder: Path, device) -> "Kimodo":
        """``folder`` holds model.safetensors and stats/motion/{global_root,local_root,body}."""
        folder = Path(folder)
        model = cls(folder / "stats" / "motion")
        state = load_file(folder / "model.safetensors")
        model.denoiser.load_state_dict({k.replace("denoiser.backbone.", ""): v for k, v in state.items()})
        return model.to(device).eval()

    @torch.inference_mode()
    def generate(self, observed, mask, first_heading_angle, *, steps=100, weight=2.0, generator=None):
        """``observed`` and ``mask`` are (B, T, dim), in real units; returns features (B, T, dim)."""
        diffusion = Diffusion(steps, observed.device)
        observed = self.motion_rep.normalize(observed)
        mask = mask.to(observed.dtype)
        x = torch.randn(observed.shape, device=observed.device, generator=generator)
        batch = len(x)
        # one batch: with the constraints, then without them
        both_mask = torch.cat([mask, 0 * mask])
        both_observed = torch.cat([observed, observed])
        heading = first_heading_angle.expand(batch).repeat(2)
        for index in reversed(range(steps)):
            timestep = diffusion.timesteps[index].expand(2 * batch)
            constrained, free = self.denoiser(torch.cat([x, x]), timestep, heading, both_mask, both_observed).chunk(2)
            x = diffusion.step(x, free + weight * (constrained - free), index)
        return self.motion_rep.unnormalize(x)
