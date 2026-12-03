"""Phase 0 environment check: is this machine ready to train ChessZero?

Usage::

    python scripts/check_env.py            # PyTorch + CUDA + Rust extension
    python scripts/check_env.py --onnx     # also check ONNX Runtime execution providers

Exit code 0 means every required check passed.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time


def ok(msg: str) -> None:
    print(f"  [ok]   {msg}")


def bad(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def warn(msg: str) -> None:
    print(f"  [warn] {msg}")


def check_torch() -> bool:
    print("PyTorch")
    try:
        import torch
    except ImportError:
        bad("torch not installed (see README Quick start for the CUDA 12.8+ wheel)")
        return False
    ok(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        bad("torch.cuda.is_available() is False (CPU-only wheel, or driver problem)")
        return False
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    ok(f"GPU: {name}, compute capability {major}.{minor}")
    arch = f"sm_{major}{minor}"
    if arch not in torch.cuda.get_arch_list():
        bad(f"this torch build has no kernels for {arch}: install a CUDA 12.8+ (cu128+) wheel")
        return False
    ok(f"{arch} kernels present")
    free, total = torch.cuda.mem_get_info()
    ok(f"VRAM: {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
    if not torch.cuda.is_bf16_supported():
        warn("bf16 not supported; set train.precision: fp16")

    # A quick bf16 matmul to prove kernels actually run, and a rough speed number.
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    tflops = 20 * 2 * 4096**3 / (time.perf_counter() - t0) / 1e12
    ok(f"bf16 matmul runs: ~{tflops:.0f} TFLOPS (large-matrix peak; real nets get less)")
    return True


def check_core() -> bool:
    print("Rust extension (chesszero._core)")
    try:
        from chesszero import _core, constants
    except ImportError as e:
        bad(f"cannot import chesszero._core ({e}); run `uv pip install -e .`")
        return False
    if (_core.NUM_PLANES, _core.POLICY_SIZE) != (constants.NUM_PLANES, constants.POLICY_SIZE):
        bad("Rust and Python constants disagree; rebuild the extension")
        return False
    ok(f"chesszero._core {_core.__version__} imported, constants match")
    return True


def check_onnx() -> bool:
    print("ONNX Runtime (Phase 5)")
    try:
        import onnxruntime as ort
    except ImportError:
        warn("onnxruntime not installed (`uv pip install onnxruntime-gpu`); skipping")
        return True
    providers = ort.get_available_providers()
    ok(f"onnxruntime {ort.__version__}: {', '.join(providers)}")
    if "CUDAExecutionProvider" not in providers:
        warn("no CUDAExecutionProvider: the app would run on CPU")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", action="store_true", help="also check ONNX Runtime")
    args = parser.parse_args()
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()}")
    results = [check_torch(), check_core()]
    if args.onnx:
        results.append(check_onnx())
    print("\nAll required checks passed." if all(results) else "\nSome checks failed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
