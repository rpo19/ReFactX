#!/usr/bin/env bash
# Conda env for the llama.cpp backend (refactx/llamacpp_backend.py).
# Builds llama-cpp-python with CUDA. CUDA_ARCH: 75 = T4, 80 = A100, 90 = H100.
set -euo pipefail
ENV_NAME=${ENV_NAME:-refactx_llama}
CUDA_ARCH=${CUDA_ARCH:-75}
CUDA_VERSION=${CUDA_VERSION:-13.0}   # must not exceed the driver's CUDA version (nvidia-smi)
REPO=$(cd "$(dirname "$0")/.." && pwd)

conda create -y -n "$ENV_NAME" -c nvidia -c conda-forge python=3.11 \
    cuda-version="$CUDA_VERSION" cuda-nvcc cuda-cudart-dev libcublas-dev cuda-nvml-dev cmake ninja
E=$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.prefix)')
# the env's libstdc++ must win over the system one
conda env config vars set -n "$ENV_NAME" LD_LIBRARY_PATH="$E/lib"

"$E/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
"$E/bin/pip" install -e "$REPO" "transformers>=5.3" accelerate datasets redis pytest gguf
PATH="$E/bin:$PATH" CUDACXX="$E/bin/nvcc" CUDAToolkit_ROOT="$E" CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) \
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH -DLLAMA_CURL=off" \
    "$E/bin/pip" install --no-cache-dir llama-cpp-python==0.3.38
LD_LIBRARY_PATH="$E/lib" "$E/bin/python" -c \
    "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(); print('llama.cpp CUDA ok')"
