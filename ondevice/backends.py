"""Backend selection for Apple Silicon (MPS, Core ML execution provider) with CPU fallback."""
from __future__ import annotations

import platform
import subprocess
import sys


def apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def chip():
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def torch_device(requested="auto"):
    import torch
    if requested == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return requested


def ort_providers(requested="auto"):
    import onnxruntime as ort
    have = ort.get_available_providers()
    if requested in ("auto", "coreml") and "CoreMLExecutionProvider" in have:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    if requested == "coreml":
        raise RuntimeError(f"CoreMLExecutionProvider not available (have {have})")
    return ["CPUExecutionProvider"]


def sync(device):
    if device == "mps":
        import torch
        torch.mps.synchronize()


def peak_memory(device):
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    out = dict(process_peak_rss_mib=round(rss, 1))
    if device == "mps":
        import torch
        out["mps_driver_allocated_mib"] = round(torch.mps.driver_allocated_memory() / 2 ** 20, 1)
    return out
