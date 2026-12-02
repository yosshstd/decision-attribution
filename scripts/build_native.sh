#!/usr/bin/env bash
set -euo pipefail

mode="${1:-cuda}"
if [[ "$mode" != "cpu" && "$mode" != "cuda" ]]; then
  echo "usage: $0 [cpu|cuda]" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/.." && pwd)"
cache_root="${DECISION_ATTRIBUTION_HOME:-$project_dir/.cache}"
llama_dir="${LLAMA_TQ_DIR:-$cache_root/llama-tq}"
patch_file="$project_dir/native/llama-tq-attribution.patch"
pinned_commit="f572e7348edafba2df338a50e3fd8403b8855d4b"
build_jobs="${BUILD_JOBS:-$(nproc)}"
if (( build_jobs > 8 )); then
  build_jobs=8
fi

if [[ ! -d "$llama_dir/.git" ]]; then
  mkdir -p "$(dirname "$llama_dir")"
  git clone https://github.com/LL4nc33/llama-tq.git "$llama_dir"
fi

git -C "$llama_dir" checkout "$pinned_commit"
if ! grep -q "llama_attribution_eval" "$llama_dir/include/llama.h"; then
  git -C "$llama_dir" apply "$patch_file"
fi

if [[ "$mode" == "cpu" ]]; then
  build_dir="${LLAMA_TQ_BUILD_DIR:-$llama_dir/build-attribution}"
  cmake -S "$llama_dir" -B "$build_dir" \
    -DGGML_CUDA=OFF \
    -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "$build_dir" -j "$build_jobs" --target llama-attribution
  echo "$build_dir/bin/llama-attribution"
  exit 0
fi

cuda_home="${CUDA_HOME:-}"
if [[ -z "$cuda_home" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    cuda_home="$(dirname "$(dirname "$(command -v nvcc)")")"
  else
    echo "CUDA_HOME is unset and nvcc was not found" >&2
    exit 2
  fi
fi

nvcc="$cuda_home/bin/nvcc"
if [[ ! -x "$nvcc" ]]; then
  nvcc="$cuda_home/lib/nvidia-cuda-toolkit/bin/nvcc"
  if [[ ! -x "$nvcc" ]]; then
    echo "nvcc not found under CUDA_HOME=$cuda_home" >&2
    exit 2
  fi
fi

host_cxx="${CUDA_HOST_CXX:-}"
host_cc="${CUDA_HOST_CC:-}"
if [[ -z "$host_cxx" ]]; then
  host_cxx="$(command -v g++-12 || true)"
fi
if [[ -z "$host_cxx" ]]; then
  host_cxx="$(command -v g++)"
fi
if [[ -z "$host_cc" ]]; then
  host_cc="$(command -v gcc-12 || true)"
fi
if [[ -z "$host_cc" ]]; then
  host_cc="$(command -v gcc)"
fi

build_dir="${LLAMA_TQ_BUILD_DIR:-$llama_dir/build-cuda-attribution}"
cuda_lib_dir="$cuda_home/lib64"
if [[ ! -d "$cuda_lib_dir" ]]; then
  cuda_lib_dir="$cuda_home/lib/x86_64-linux-gnu"
fi
cuda_flags="-I$cuda_home/include --compiler-bindir=$host_cxx"
cmake -S "$llama_dir" -B "$build_dir" \
  -DGGML_CUDA=ON \
  -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$host_cc" \
  -DCMAKE_CXX_COMPILER="$host_cxx" \
  -DCUDAToolkit_ROOT="$cuda_home" \
  -DCMAKE_CUDA_COMPILER="$nvcc" \
  "-DCMAKE_CUDA_FLAGS=$cuda_flags" \
  "-DCMAKE_EXE_LINKER_FLAGS=-L$cuda_lib_dir -Wl,-rpath-link,$cuda_lib_dir -Wl,-rpath,$cuda_lib_dir" \
  "-DCMAKE_SHARED_LINKER_FLAGS=-L$cuda_lib_dir -Wl,-rpath-link,$cuda_lib_dir"
cmake --build "$build_dir" -j "$build_jobs" --target llama-attribution
echo "$build_dir/bin/llama-attribution"
