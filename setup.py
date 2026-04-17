import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Link against a CUDA 12.8 libcudart that matches PyTorch 2.10+cu128, rather than
# whatever system nvcc happens to be installed. Override via CUDA128_HOME env var.
CUDA128_HOME = os.environ.get("CUDA128_HOME", "/usr/local/cuda-12.8")
TORCH_CUDART_LIB = f"{CUDA128_HOME}/targets/x86_64-linux/lib"

setup(
    name="qwen35_megakernel_bf16",
    ext_modules=[
        CUDAExtension(
            name="qwen35_megakernel_bf16_C",
            sources=[
                "torch_bindings.cpp",
                "kernel.cu",
                "prefill.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-arch=sm_120a",
                    "--use_fast_math",
                    "-std=c++17",
                    "-DNUM_BLOCKS=84",
                    "-DBLOCK_SIZE=512",
                    "-DLM_NUM_BLOCKS=512",
                    "-DLM_BLOCK_SIZE=256",
                    "-Xptxas=-v",
                ],
            },
            libraries=["cublas"],
            library_dirs=[TORCH_CUDART_LIB],
            extra_link_args=[f"-Wl,-rpath,{TORCH_CUDART_LIB}"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
