#!/bin/sh
set -eu
b=runs/l2/build
cmake -S bellows-llama -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_ACCELERATE=ON \
  -DTOSH_ENABLE_DYNAMIC_MOE=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_CXX_FLAGS="-DTOSH_VERSION=0.89.0"
cmake --build "$b" -j 16 --target llama-server
clang -fobjc-arc -O2 -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics crates/bellows-lab/live/monitor.m -o runs/l2/monitor
