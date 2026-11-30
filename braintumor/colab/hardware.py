"""GPU / system detection, compatibility checks and configuration advice for whatever runtime Colab hands out.

Nothing here assumes a T4: the advice is derived from the VRAM, compute capability, CPU count, RAM and free disk that are actually present.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

GB = 2 ** 30


def _version_tuple(v: str) -> tuple:
    out = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def arch_supported(capability: tuple, arch_list: list) -> bool:
    """Can a device of ``capability`` (major, minor) run a torch build compiled for ``arch_list`` (``torch.cuda.get_arch_list()``)?

    CUDA binaries (``sm_XY``) run on any device of the SAME major architecture with minor >= Y, so an sm_86 binary runs on an sm_89 GPU (Ada, e.g. L4):
    PyTorch wheels usually ship sm_86 but not sm_89, and an exact-string match would wrongly reject them. PTX (``compute_XY``) is JIT-compiled for any
    device with capability >= XY. Arch-specific variants (``sm_90a``) are valid for that exact capability only."""
    major, minor = capability
    for a in arch_list:
        m = re.fullmatch(r"(sm|compute)_(\d+?)(\d)([af]?)", a)
        if not m:
            continue
        kind, mj, mn, suffix = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if suffix:
            if kind == "sm" and (mj, mn) == (major, minor):
                return True
        elif kind == "sm" and mj == major and mn <= minor:
            return True
        elif kind == "compute" and (mj, mn) <= (major, minor):
            return True
    return False


def cuda_kernel_works(device: int = 0) -> tuple:
    """The definitive hardware test: actually launch kernels. Returns (ok, error text)."""
    import torch
    try:
        x = torch.ones(1024, device=f"cuda:{device}")
        ok = float((x * 2).sum().item()) == 2048.0
        y = torch.nn.functional.conv3d(torch.ones(1, 1, 8, 8, 8, device=f"cuda:{device}"), torch.ones(1, 1, 3, 3, 3, device=f"cuda:{device}"))
        torch.cuda.synchronize(device)
        return bool(ok and torch.isfinite(y).all()), ""
    except Exception as exc:                     # no kernel image for this device, driver problem, ...
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def nvidia_smi_summary() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_report() -> dict:
    """Facts about the GPU torch can actually use (not what nvidia-smi alone claims)."""
    import torch
    info = {"torch": str(torch.__version__), "cuda_build": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None, "nvidia_smi": nvidia_smi_summary()}
    if not info["cuda_available"]:
        return info
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    arch_list = list(torch.cuda.get_arch_list())
    kernel_ok, kernel_err = cuda_kernel_works(0)
    info.update(
        torch_arch_list=arch_list, cuda_kernel_ok=kernel_ok, cuda_kernel_error=kernel_err,
        name=p.name, vram_total_gb=round(total / GB, 2), vram_free_gb=round(free / GB, 2), capability=f"{p.major}.{p.minor}", n_gpus=torch.cuda.device_count(),
        sm_count=p.multi_processor_count, arch_supported_by_torch=arch_supported((p.major, p.minor), arch_list),
        bf16_supported=bool(torch.cuda.is_bf16_supported()), tf32_capable=p.major >= 8)
    return info


def system_report(local_path: str = "/content", drive_path: str | None = None) -> dict:
    ram_total = ram_avail = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total, ram_avail = vm.total / GB, vm.available / GB
    except ImportError:
        pass
    probe = local_path if Path(local_path).exists() else "/"
    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count() or 1,
           "ram_total_gb": round(ram_total, 1) if ram_total else None, "ram_available_gb": round(ram_avail, 1) if ram_avail else None,
           "local_disk_free_gb": round(shutil.disk_usage(probe).free / GB, 1), "local_disk_total_gb": round(shutil.disk_usage(probe).total / GB, 1),
           "in_colab": "google.colab" in sys.modules or any(os.environ.get(k) is not None for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION"))}
    if drive_path and Path(drive_path).exists():
        try:
            du = shutil.disk_usage(drive_path)
            rep["drive_free_gb"], rep["drive_total_gb"] = round(du.free / GB, 1), round(du.total / GB, 1)
        except OSError:
            rep["drive_free_gb"] = None
    return rep


def package_versions(names=("torch", "monai", "numpy", "scipy", "nibabel", "pandas", "matplotlib", "PyYAML", "synapseclient", "tensorboard", "tqdm", "psutil")) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


@dataclass
class CompatIssue:
    level: str          # "error" | "warning"
    message: str

    def __str__(self) -> str:
        return f"[{self.level.upper()}] {self.message}"


def check_compatibility(require_gpu: bool = True) -> list[CompatIssue]:
    """Detect incompatible package / hardware combinations BEFORE training starts."""
    issues: list[CompatIssue] = []
    v = package_versions()
    for name in ("torch", "monai", "numpy", "scipy", "nibabel", "pandas", "PyYAML"):
        if v.get(name) is None:
            issues.append(CompatIssue("error", f"required package '{name}' is not installed"))
    if issues:
        return issues
    if _version_tuple(v["torch"]) < (2, 0):
        issues.append(CompatIssue("error", f"torch {v['torch']} is too old (need >= 2.0 for torch.amp.GradScaler('cuda') and weights_only loading)"))
    if _version_tuple(v["monai"]) < (1, 3):
        issues.append(CompatIssue("error", f"monai {v['monai']} is too old (the repo was developed with 1.6.2)"))
    elif v["monai"] != "1.6.2":
        issues.append(CompatIssue("warning", f"monai {v['monai']} differs from the version this repo was tested with (1.6.2); the smoke test will tell if behaviour changed"))
    if _version_tuple(v["numpy"])[0] >= 2 and _version_tuple(v["scipy"]) < (1, 13):
        issues.append(CompatIssue("warning", f"scipy {v['scipy']} is old for numpy {v['numpy']}"))
    if v.get("synapseclient") and _version_tuple(v["synapseclient"]) < (4, 11):
        issues.append(CompatIssue("warning", f"synapseclient {v['synapseclient']} < 4.11: the notebook's download code uses synapseclient.operations.get"))
    if v.get("synapseclient") and _version_tuple(v["synapseclient"])[0] >= 5:
        issues.append(CompatIssue("warning", f"synapseclient {v['synapseclient']} is a new major version this notebook was not written against"))
    import torch
    if require_gpu:
        if not torch.cuda.is_available():
            issues.append(CompatIssue("error", "no CUDA GPU visible to torch (Runtime > Change runtime type > select a GPU, then reconnect)"))
        else:
            g = gpu_report()
            if not g.get("cuda_kernel_ok", False):
                issues.append(CompatIssue("error", f"a real CUDA kernel failed on {g['name']} with torch {g['torch']} (CUDA {g['cuda_build']}): {g.get('cuda_kernel_error')}. "
                                                   f"Kernels in this build: {', '.join(g.get('torch_arch_list', []))}"))
            elif not g.get("arch_supported_by_torch", True):
                issues.append(CompatIssue("warning", f"{g['name']} (capability {g['capability']}) is not covered by the listed kernels of this torch build "
                                                     f"({', '.join(g.get('torch_arch_list', []))}) but a real CUDA kernel ran fine - continuing"))
            if g.get("vram_total_gb", 99) < 8:
                issues.append(CompatIssue("warning", f"only {g['vram_total_gb']} GB VRAM: 128^3 patches need micro-batch 1 (+ gradient accumulation)"))
    return issues


def tiny_forward_backward(arch: str = "segresnet", size: int = 64, amp: bool = True, device: str = "cuda") -> dict:
    """Run one real forward/backward with the project's model on random data - proves torch+MONAI+CUDA+AMP work together."""
    import time
    import torch
    from ..model import build_model
    dev = torch.device(device)
    model = build_model(arch).to(dev)
    x = torch.randn(1, 4, size, size, size, device=dev)
    t = time.time()
    with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
        y = model(x)
        loss = y.float().mean()
    loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ok = tuple(y.shape) == (1, 3, size, size, size) and bool(torch.isfinite(loss))
    return {"output_shape": tuple(y.shape), "finite": bool(torch.isfinite(loss)), "ok": ok, "seconds": round(time.time() - t, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated(dev) / GB, 2) if dev.type == "cuda" else None}


def set_runtime_flags(cudnn_benchmark: bool = True, allow_tf32: bool = True, expandable_segments: bool = True) -> dict:
    """cuDNN autotuning pays off here because training crops and sliding windows have a fixed (128^3) shape; TF32 only affects fp32 paths on sm>=80."""
    import torch
    if expandable_segments and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and not torch.cuda.is_initialized():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    return {"cudnn_benchmark": torch.backends.cudnn.benchmark, "tf32": torch.backends.cuda.matmul.allow_tf32,
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}


def gpu_memory_snapshot(device=None) -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    dev = torch.device(device or "cuda")
    free, total = torch.cuda.mem_get_info(dev)
    return {"allocated_gb": round(torch.cuda.memory_allocated(dev) / GB, 3), "reserved_gb": round(torch.cuda.memory_reserved(dev) / GB, 3),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated(dev) / GB, 3), "free_gb": round(free / GB, 2), "total_gb": round(total / GB, 2)}


@dataclass
class Recommendation:
    micro_batch: int
    num_workers: int
    amp_dtype: str
    cache_mode: str
    notes: list[str] = field(default_factory=list)


def recommend(gpu: dict, system: dict, effective_batch: int = 2, n_train: int = 876, n_val: int = 188, est_cache_gb_per_case: float = 0.045,
              est_val_cache_gb_per_case: float = 0.12) -> Recommendation:
    """Hardware-aware advice. ``est_*`` are per-case cache sizes (measure them in the notebook: they depend on the brain crop)."""
    notes: list[str] = []
    free = gpu.get("vram_free_gb", 0.0)
    micro = 4 if free >= 20 else 2 if free >= 11 else 1                    # same thresholds as braintumor.train.adapt_batch (7 GB/sample at 128^3 + AMP)
    micro = max(1, min(micro, effective_batch))
    if micro < effective_batch:
        notes.append(f"VRAM {free:.0f} GB free: micro-batch {micro} with gradient accumulation x{-(-effective_batch // micro)} keeps the effective batch at {effective_batch}")
    elif free >= 20 and effective_batch <= 2:
        notes.append(f"{free:.0f} GB free would allow a larger batch, but the effective batch stays {effective_batch} on purpose (changing it changes the optimisation; "
                     "raise BATCH_SIZE only as a deliberate, documented experiment)")
    cpus = system.get("cpu_count", 2)
    workers = max(2, min(cpus, 8))
    if cpus <= 2:
        notes.append("2 vCPUs: data augmentation will probably be the bottleneck (a High-RAM / more-CPU runtime helps more than a bigger GPU)")
    cap = tuple(int(x) for x in str(gpu.get("capability", "0.0")).split("."))
    amp = "bfloat16" if gpu.get("bf16_supported") and cap >= (8, 0) else "float16"
    if amp == "bfloat16":
        notes.append("Ampere+ GPU: bfloat16 is available (no GradScaler needed), but the repo's recipe is float16 + GradScaler, so float16 stays the default")
        amp = "float16"
    need = n_train * est_cache_gb_per_case + n_val * est_val_cache_gb_per_case
    disk = system.get("local_disk_free_gb", 0.0)
    if disk and need > 0.85 * disk:
        cache = "none"
        notes.append(f"local disk ({disk:.0f} GB free) is too small for the ~{need:.0f} GB MONAI cache: use CACHE_MODE='none' (slower) or cache only the validation set")
    else:
        cache = "persistent"
        notes.append(f"MONAI persistent cache needs roughly {need:.0f} GB of local disk ({disk:.0f} GB free); it is rebuilt after a runtime reset (the first epoch is slower)")
    return Recommendation(micro, workers, amp, cache, notes)
