"""Verify Python, PyTorch, torchvision, CUDA, GPU arch support, and GPU compute.

Exit codes:
    0  All checks passed
    2  torch is not installed (ImportError)
    3  torch failed to load a native library / DLL (OSError)
    4  CPU-only PyTorch build (torch.version.cuda is None)
    5  No CUDA device available to PyTorch
    6  Detected GPU compute architecture missing from torch.cuda.get_arch_list()
    7  GPU compute check (matmul, conv2d, or torchvision.ops.nms) failed
"""

from __future__ import annotations

import platform
import re
import sys
import time
from typing import Iterable

MIB = 1024 * 1024
_SM_ARCH_RE = re.compile(r"^sm_(\d+)$")

EXIT_OK = 0
EXIT_TORCH_MISSING = 2
EXIT_TORCH_LOAD_ERROR = 3
EXIT_CPU_ONLY = 4
EXIT_NO_CUDA_DEVICE = 5
EXIT_ARCH_MISSING = 6
EXIT_COMPUTE_FAILED = 7


def fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / MIB:,.1f} MiB ({num_bytes / (1024 ** 3):.2f} GiB)"


def find_compatible_arch(major: int, minor: int, arch_list: Iterable[str]) -> str | None:
    """Return the highest binary-compatible `sm_<XY>` entry for compute capability (major, minor).

    Per NVIDIA CUDA binary compatibility rules, cubins compiled for the same major
    version and a minor version <= the GPU's minor version run on that GPU
    (e.g. `sm_86` runs on `8.9` RTX 40-series GPUs). Entries that are not strictly
    `sm_<digits>` (such as `compute_*` or `sm_90a`) are ignored.
    """
    best: tuple[int, str] | None = None
    for entry in arch_list:
        match = _SM_ARCH_RE.match(entry)
        if not match:
            continue
        digits = match.group(1)
        if len(digits) < 2:
            continue
        entry_major, entry_minor = divmod(int(digits), 10)
        if entry_major == major and entry_minor <= minor:
            if best is None or entry_minor > best[0]:
                best = (entry_minor, entry)
    return best[1] if best is not None else None


def fail(message: str, code: int) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return code


def check_matmul(torch, device, dtype, name: str, atol: float, rtol: float) -> float:
    torch.manual_seed(0)
    m, k, n = 1024, 1024, 1024
    a_cpu = torch.randn(m, k, dtype=torch.float32)
    b_cpu = torch.randn(k, n, dtype=torch.float32)
    ref = a_cpu @ b_cpu

    a_gpu = a_cpu.to(device=device, dtype=dtype)
    b_gpu = b_cpu.to(device=device, dtype=dtype)

    # Warm up and time
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = a_gpu @ b_gpu
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0

    out_cpu = out.to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(out_cpu).all():
        raise RuntimeError(f"matmul ({name}) produced non-finite values")
    max_abs = (out_cpu - ref).abs().max().item()
    denom = ref.abs().clamp_min(1.0)
    max_rel = ((out_cpu - ref).abs() / denom).max().item()
    ok = torch.allclose(out_cpu, ref, atol=atol, rtol=rtol)
    status = "OK" if ok else "MISMATCH"
    print(
        f"  matmul {name:4s} [{m}x{k} @ {k}x{n}]: {ms:6.3f} ms | "
        f"max_abs={max_abs:.3e} | max_rel={max_rel:.3e} | {status}"
    )
    if not ok:
        raise RuntimeError(
            f"matmul ({name}) failed tolerance check "
            f"(max_abs={max_abs:.3e}, atol={atol}, rtol={rtol})"
        )
    return ms


def check_conv2d(torch, device, dtype, name: str, atol: float, rtol: float) -> float:
    torch.manual_seed(1)
    x_cpu = torch.randn(4, 32, 64, 64, dtype=torch.float32)
    w_cpu = torch.randn(64, 32, 3, 3, dtype=torch.float32)
    ref = torch.nn.functional.conv2d(x_cpu, w_cpu, padding=1)

    x_gpu = x_cpu.to(device=device, dtype=dtype)
    w_gpu = w_cpu.to(device=device, dtype=dtype)

    _ = torch.nn.functional.conv2d(x_gpu, w_gpu, padding=1)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = torch.nn.functional.conv2d(x_gpu, w_gpu, padding=1)
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0

    out_cpu = out.to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(out_cpu).all():
        raise RuntimeError(f"conv2d ({name}) produced non-finite values")
    max_abs = (out_cpu - ref).abs().max().item()
    denom = ref.abs().clamp_min(1.0)
    max_rel = ((out_cpu - ref).abs() / denom).max().item()
    ok = torch.allclose(out_cpu, ref, atol=atol, rtol=rtol)
    status = "OK" if ok else "MISMATCH"
    print(
        f"  conv2d {name:4s} [4x32x64x64, 3x3->64]: {ms:6.3f} ms | "
        f"max_abs={max_abs:.3e} | max_rel={max_rel:.3e} | {status}"
    )
    if not ok:
        raise RuntimeError(
            f"conv2d ({name}) failed tolerance check "
            f"(max_abs={max_abs:.3e}, atol={atol}, rtol={rtol})"
        )
    return ms


def check_torchvision_nms(torch, device) -> float:
    import torchvision

    # Three boxes: box 0 and box 1 overlap strongly (IoU > 0.5), box 2 is separate.
    boxes_cpu = torch.tensor(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [20.0, 20.0, 30.0, 30.0],
        ],
        dtype=torch.float32,
    )
    scores_cpu = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32)
    ref = torchvision.ops.nms(boxes_cpu, scores_cpu, iou_threshold=0.5)

    boxes_gpu = boxes_cpu.to(device=device)
    scores_gpu = scores_cpu.to(device=device)

    _ = torchvision.ops.nms(boxes_gpu, scores_gpu, iou_threshold=0.5)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    keep = torchvision.ops.nms(boxes_gpu, scores_gpu, iou_threshold=0.5)
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0

    keep_cpu = keep.to(device="cpu")
    ok = torch.equal(keep_cpu, ref)
    status = "OK" if ok else "MISMATCH"
    print(
        f"  torchvision {torchvision.__version__} nms [3 boxes]: {ms:6.3f} ms | "
        f"keep={keep_cpu.tolist()} (ref={ref.tolist()}) | {status}"
    )
    if not ok:
        raise RuntimeError(
            f"torchvision.ops.nms mismatch (got {keep_cpu.tolist()}, expected {ref.tolist()})"
        )
    return ms


def main() -> int:
    print("=== camera-flux environment check ===")
    print(f"Python:   {sys.version.splitlines()[0]} ({sys.executable})")
    print(f"Platform: {platform.platform()}")

    try:
        import torch
    except ImportError as exc:
        return fail(
            f"PyTorch (torch) is not installed in this environment: {exc}",
            code=EXIT_TORCH_MISSING,
        )
    except OSError as exc:
        return fail(
            f"PyTorch (torch) failed to load a native library/DLL: {exc}. "
            "Check Visual C++ Redistributable, CUDA runtime DLLs, or recreate the venv.",
            code=EXIT_TORCH_LOAD_ERROR,
        )

    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA (build): {torch.version.cuda}")
    cudnn_ver = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    print(f"cuDNN:    {cudnn_ver}")

    if torch.version.cuda is None:
        return fail(
            "CPU-only PyTorch build detected (torch.version.cuda is None). "
            "Install a CUDA wheel from https://download.pytorch.org/whl/cu132.",
            code=EXIT_CPU_ONLY,
        )

    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return fail(
            "No CUDA GPU is available to PyTorch (torch.cuda.is_available() is False). "
            "Check the NVIDIA driver and ensure a compatible CUDA wheel is installed.",
            code=EXIT_NO_CUDA_DEVICE,
        )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    device_arch = f"sm_{props.major}{props.minor}"
    arch_list = torch.cuda.get_arch_list()
    matched_arch = find_compatible_arch(props.major, props.minor, arch_list)

    print(
        f"Device 0: {props.name} | compute capability {props.major}.{props.minor} "
        f"({device_arch}) | SMs={props.multi_processor_count}"
    )
    print(f"Compiled arches: {', '.join(arch_list)}")
    if matched_arch is None:
        return fail(
            f"No binary-compatible CUDA architecture for '{device_arch}' ({props.name}) "
            f"in torch.cuda.get_arch_list(): {arch_list}. "
            "Install a PyTorch build compiled for the same major version and minor <= "
            f"{props.minor}.",
            code=EXIT_ARCH_MISSING,
        )
    print(f"Matched arch: {matched_arch}")

    free_before, total_bytes = torch.cuda.mem_get_info(device)
    print(f"VRAM total:       {fmt_mib(total_bytes)}")
    print(f"VRAM free (init): {fmt_mib(free_before)}")

    print("\n=== GPU compute verification (vs CPU fp32 reference) ===")
    torch.cuda.reset_peak_memory_stats(device)
    try:
        print(
            f"  matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
            f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}"
        )
        fp32_atol = 1e-1 if torch.backends.cuda.matmul.allow_tf32 else 1e-3
        fp32_conv_atol = 2e-1 if torch.backends.cudnn.allow_tf32 else 1e-3

        check_matmul(torch, device, torch.float32, "fp32", atol=fp32_atol, rtol=1e-2)
        check_matmul(torch, device, torch.float16, "fp16", atol=1e-1, rtol=1e-2)
        check_matmul(torch, device, torch.bfloat16, "bf16", atol=1.0, rtol=5e-2)

        check_conv2d(torch, device, torch.float32, "fp32", atol=fp32_conv_atol, rtol=1e-2)
        check_conv2d(torch, device, torch.float16, "fp16", atol=2e-1, rtol=2e-2)
        check_conv2d(torch, device, torch.bfloat16, "bf16", atol=1.0, rtol=5e-2)

        check_torchvision_nms(torch, device)
    except Exception as exc:  # noqa: BLE001
        return fail(f"GPU compute check failed: {exc}", code=EXIT_COMPUTE_FAILED)

    torch.cuda.synchronize(device)
    free_after, total_after = torch.cuda.mem_get_info(device)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    print("\n=== VRAM summary ===")
    print(f"  total:         {fmt_mib(total_after)}")
    print(f"  free (after):  {fmt_mib(free_after)}")
    print(f"  peak alloc:    {fmt_mib(peak_alloc)}")
    print(f"  peak reserved: {fmt_mib(peak_reserved)}")
    print("\nPASS: PyTorch GPU environment verified.")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
