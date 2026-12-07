import os
import platform
import random
import re
import sys
from importlib.metadata import PackageNotFoundError, version


def configure_device(device):
    """Call before importing PyTorch or Transformers."""
    if not isinstance(device, str):
        raise ValueError("device must be cpu, cuda, or cuda:<physical index>")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if device == "cpu":
        selection = ""
        target = "cpu"
    else:
        match = re.fullmatch(r"cuda(?::([0-9]+))?", device)
        if not match:
            raise ValueError("device must be cpu, cuda, or cuda:<physical index>")
        selection = str(int(match.group(1) or "1"))
        if selection == "0" or (visible is not None and any(
            re.fullmatch(r"0+", index.strip()) for index in visible.split(",")
        )):
            raise ValueError("Physical GPU 0 is reserved")
        target = "cuda:0"
    if "torch" in sys.modules and (visible != selection or (
        target != "cpu" and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
    )):
        raise RuntimeError("Configure CUDA visibility before importing PyTorch")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = selection
    return target


def setup_torch(target, seed, precision):
    import torch

    random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    device = torch.device(target)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Physical CUDA GPU {os.environ['CUDA_VISIBLE_DEVICES']} is unavailable")
        torch.cuda.manual_seed_all(seed)
    if precision not in {"auto", "fp32", "bf16", "fp16"}:
        raise ValueError("precision must be auto, fp32, bf16 or fp16")
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if precision == "fp16" and device.type == "cpu":
        raise ValueError("CPU runs require fp32 or bf16")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected GPU lacks BF16 support")
    dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    return device, dtype, precision


def run_environment(device, precision):
    import torch

    packages = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "PyYAML", "huggingface-hub",
                 "opencc-python-reimplemented", "rapidfuzz", "pyahocorasick"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": packages,
        "device": str(device),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES") or None,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "precision": precision,
    }
