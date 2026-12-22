# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The part of NVIDIA Kimodo that camera-flux needs: constrained generation on SOMA30 with an empty text.

Source: https://github.com/nv-tlabs/kimodo, commit e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954 (Apache-2.0,
see LICENSE here). Changed for camera-flux: cut down to inference; no text encoder, hydra, omegaconf,
pydantic, registry, downloads or post-processing; the model configuration is written in the code;
several upstream files are merged into one. Each file lists its own changes.
"""
