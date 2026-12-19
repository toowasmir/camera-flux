# Phase 0 research: shared contract

Every Phase 0 report follows this file, so the reports can be compared and merged.

## File ownership

| Task | Owns (writes nothing else) |
| --- | --- |
| 0A environment | `docs/research/0A-environment.md`, `scripts/check_env.py`, `requirements/torch.txt` |
| 0B pose models | `docs/research/0B-pose.md` |
| 0C matte models | `docs/research/0C-matte.md` |
| 0D licences | `docs/research/0D-licences.md` |
| 0E export and camera | `docs/research/0E-export-camera.md` |
| Audit | `docs/research/0Z-audit.md` |

## Target machine

Windows 11 native (WSL is not installed), RTX 5070 12 GB (Blackwell, about 1.4 GB
already used by the desktop), 16 GB system RAM, system Python 3.13, `uv` available,
no `ffmpeg` on PATH, Blender 2.93 installed.

## Project constraints

- Open source on GitHub. Other people will install and use it.
- Everything runs locally. No cloud inference, no telemetry, no uploads.
- Input is one ordinary phone video, possibly handheld.
- Output: skeleton animation (BVH and FBX), a per-frame alpha matte, and camera motion if feasible.

## Evidence rules

1. Every factual claim that affects a decision carries a source URL. For a licence, the
   source is the LICENSE file or model card itself, not a blog post or a summary.
2. Mark each claim: **[V]** read at the primary source or measured on this machine,
   **[R]** reported by a secondary source, **[U]** unverified or inferred.
   A VRAM or speed number names the GPU and resolution it was measured on.
3. "Not found" is a valid answer. Never fill a gap with a guess.
4. Code licence, weights licence, body-model licence and training-data terms are four
   separate questions. Answer each one.
5. Record the date each source was read, and the repository's last commit date.

## Candidate table (0B and 0C)

| Name | Year | Repo | Output | Code licence | Weights licence | Extra required assets | VRAM | Native Windows | RTX 50 / recent PyTorch | Maintained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Licence table (0D)

| Component | Kind (code / weights / body model / data / library) | Licence | Commercial use | Redistribution | Copyleft | Registration required | Can our repo depend on it | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

"Can our repo depend on it" is one of: `yes`, `optional, user downloads it`, `no`.

## Report ending

Every report ends with three sections: **Recommendation** (one first choice and one
fallback, with the reason), **Risks**, **Open questions for the user**.
