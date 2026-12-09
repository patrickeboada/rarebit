"""The compute device and the CPU thread count. Every command and function that takes a device accepts:

- auto, the default (also None or an empty name): the RAREBIT_DEVICE environment variable when it is set; otherwise
  the first GPU when the installed PyTorch can use it (a CUDA build made for the GPU's architecture, or a ROCm
  build); otherwise the CPU;
- cpu; gpu or cuda, the first GPU (cuda:0); or cuda:N.

Any other name is an InputError, and so is a CUDA GPU that torch does not find. Apple GPUs (mps) are not supported:
the CVAE members' training uses torch.binomial, which mps lacks.

CPU results depend on torch's thread count, so resolving a device also sets it, to the RAREBIT_TORCH_THREADS
environment variable (default 4): every command, and every Python function that takes a device, fits and predicts
with the same count. rarebit train records it in run_contract.json (torch_threads), so a resume cannot change it.

GPU and CPU fits of the same data give slightly different numbers, and GPU fits can differ from run to run, so use
the CPU when results must repeat exactly.
"""

from __future__ import annotations

import functools
import os
import re
import warnings

from rarebit.errors import InputError

AUTO = "auto"
ENVIRONMENT = "RAREBIT_DEVICE"
THREADS = "RAREBIT_TORCH_THREADS"
DEFAULT_THREADS = 4
NAMES = "auto, cpu, gpu, cuda or cuda:N"
HELP = ("auto (default): the first GPU when the installed PyTorch can use it, else the CPU; or cpu, gpu (cuda:0), "
        "cuda:N; Apple GPUs (mps) are not supported. RAREBIT_DEVICE sets the default, and RAREBIT_TORCH_THREADS "
        "the CPU threads (default 4)")


@functools.lru_cache(maxsize=None)
def cuda_usable() -> bool:
    """Whether torch finds a GPU that the installed PyTorch can use (the first GPU): a CUDA build made for its
    architecture, or a ROCm build. A CUDA build with an empty architecture list counts as usable, as in torch's own
    check.

    A CUDA build can also run on a GPU of a newer architecture by compiling its PTX kernels when first used, which
    makes the first use slow; auto then keeps to the CPU, with a warning.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        return True  # a ROCm build: the architecture check below is CUDA's, and torch skips it there too
    built = torch.cuda.get_arch_list()
    if not built:
        return True
    major, minor = torch.cuda.get_device_capability(0)
    numbers = [int(digits) for arch in built if arch.startswith("sm_") and (digits := re.sub(r"\D", "", arch))]
    # kernels built for one architecture run on the GPUs of the same major version (the rule torch itself checks)
    if any(number // 10 == major for number in numbers):
        return True
    # PTX for an architecture at or below the GPU's is compiled for it when first used
    ptx = [int(match.group(1)) for arch in built if (match := re.fullmatch(r"compute_(\d+)", arch))]
    if any(number <= 10 * major + minor for number in ptx):
        advice = ("PyTorch can still run on it by compiling its kernels when first used, which is slow: choose it "
                  "with --device gpu, or install a PyTorch built for it.")
    else:
        advice = "This PyTorch cannot run on it; install a PyTorch built for it to use the GPU."
    warnings.warn(f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}) is not among the architectures PyTorch "
                  f"{torch.__version__} was built for ({', '.join(built)}), so rarebit uses the CPU. {advice}",
                  stacklevel=3)
    return False


def device_name(device) -> str | None:
    """The canonical form of a device name, without looking for GPUs: auto (for auto, None, or an empty or blank
    name), cpu, or cuda:N (gpu and cuda are cuda:0, and leading zeros of N are dropped); None for any other name."""
    name = "" if device is None else str(device).strip().lower()
    if name in ("", AUTO, "cpu"):
        return name or AUTO
    if name in ("gpu", "cuda"):
        return "cuda:0"
    match = re.fullmatch(r"cuda:([0-9]+)", name)
    return f"cuda:{int(match.group(1))}" if match else None


def configure_threads() -> int:
    """Set torch's CPU thread count to RAREBIT_TORCH_THREADS (default 4 when it is unset or empty) and return it. A
    value that is not a whole number of at least 1 is an InputError."""
    value = os.environ.get(THREADS, "").strip()
    try:
        count = int(value) if value else DEFAULT_THREADS
    except ValueError:
        count = 0
    if count < 1:
        raise InputError(f"{THREADS}={os.environ[THREADS]!r}: not a thread count; set it to a whole number of at "
                         f"least 1, or unset it (default {DEFAULT_THREADS})")
    import torch

    torch.set_num_threads(count)
    return count


def resolve_device(device: str | None = AUTO) -> str:
    """The torch device a device option names (see above): cpu or cuda:N. A name that is not a device, mps, or a
    CUDA GPU that torch does not find is an InputError. Also sets torch's CPU thread count (configure_threads)."""
    name, where, fix = device_name(device), f"device {device!r}", None
    if name == AUTO and os.environ.get(ENVIRONMENT, "").strip():
        # fix it in RAREBIT_DEVICE: auto would read it again
        device = os.environ[ENVIRONMENT]
        name, where, fix = device_name(device), f"{ENVIRONMENT}={device!r}", f"fix or unset {ENVIRONMENT}"
    if name is None:
        if str(device).strip().lower().partition(":")[0] == "mps":
            problem = ("Apple GPUs (mps) are not supported, because the CVAE members' training uses torch.binomial, "
                       "which mps lacks; use cpu")
        else:
            problem = f"not a device; use {NAMES}"
        raise InputError(f"{where}: {problem}" + (f" ({fix})" if fix else ""))
    if name == AUTO:
        name = "cuda:0" if cuda_usable() else "cpu"
    elif name != "cpu":
        import torch

        found = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if int(name.partition(":")[2]) >= found:
            raise InputError(f"{where}: torch finds {found} CUDA GPU(s); "
                             + (fix or "use cpu, or auto to use a GPU when there is one"))
    configure_threads()
    return name
