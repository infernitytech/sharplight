#!/usr/bin/env bash
# tools/android-check/fetch-models.sh DIR — the models of android.yml's checks (#708), each checked against its SHA-256 from the
# workflow's environment: DIR/model.gguf (AOT_MODEL_URL, SmolLM2-135M-Instruct Q8_0), DIR/mnist-12.onnx, DIR/squeezenet1.1-7.onnx.
set -euo pipefail
dir="$1"
mkdir -p "$dir"
fetch() {
    curl -fsSL --retry 3 -o "$dir/$1" "$2"
    echo "$3  $dir/$1" | sha256sum -c
}
fetch model.gguf "$AOT_MODEL_URL" "$AOT_MODEL_SHA256"
fetch mnist-12.onnx "$MNIST_URL" "$MNIST_SHA256"
fetch squeezenet1.1-7.onnx "$SQUEEZENET_URL" "$SQUEEZENET_SHA256"
