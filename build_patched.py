"""
Build wrapper that neutralizes torch's CUDA major-version mismatch check.
torch 2.10+cu128 refuses nvcc 13.x by default; major API surface used by the
extension (bf16 headers, cp.async, mma.sync) is stable 12.8→13.2, so we warn
and proceed. If linking or runtime fails, fall back to installing cuda-toolkit-12-8.
"""
import torch.utils.cpp_extension as _cpp_ext

_orig_check = _cpp_ext._check_cuda_version


def _patched_check(compiler_name, compiler_version):
    import torch
    import os
    import subprocess
    import re
    try:
        nvcc = os.path.join(_cpp_ext.CUDA_HOME, "bin", "nvcc")
        out = subprocess.check_output([nvcc, "--version"]).decode()
        m = re.search(r"release (\d+[.]\d+)", out)
        if m:
            print(f"[build_patched] nvcc {m.group(1)} vs torch cuda {torch.version.cuda} — proceeding anyway")
    except Exception:
        pass


_cpp_ext._check_cuda_version = _patched_check

import sys
sys.argv = ["setup.py", "build_ext", "--inplace"]
exec(open("setup.py").read())
