#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Uso: $0 /percorso/llama.cpp /percorso/airllm" >&2
    exit 2
fi

project=$(cd -- "$(dirname -- "$0")" && pwd)
llama=$(realpath -- "$1")
airllm=$(realpath -- "$2")
weights=$airllm/Qwen2.5-7B-Instruct
build=$project/build
source=$build/llama-src
revision=81df3f7cfaa6f99de14e792b38d5771bf427383e
model=qwen2.5-7b-instruct-q4_k_m
runtime=$build/llama/bin

test -r "$weights/model.safetensors.index.json"
test -x "$airllm/.venv/bin/python"
loop_packages=$("$airllm/.venv/bin/python" -c 'import sys, sysconfig; assert sys.version_info[:2] == (3, 12), "AirLLM richiede la .venv Python 3.12"; print(sysconfig.get_path("purelib"))')
export UV_PYTHON_INSTALL_DIR=$build/python
uv python install --no-bin 3.12
loop_python=$(uv python find --managed-python 3.12)
loop_runtime=$(dirname "$(dirname "$loop_python")")
mkdir -p "$source"
if [[ $(cat "$source/.airllm-revision" 2>/dev/null || true) != "$revision" ]]; then
    git -C "$llama" archive "$revision" | tar -x -C "$source"
    printf '%s\n' "$revision" > "$source/.airllm-revision"
fi

cmake -S "$source" -B "$build/llama" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS='-march=x86-64-v3 -mtune=znver3' \
    -DCMAKE_CXX_FLAGS='-march=x86-64-v3 -mtune=znver3' \
    -DGGML_NATIVE=OFF -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=ON
cmake --build "$build/llama" --parallel 8 --target llama-server llama-quantize llama-gguf-split

stage=$(mktemp -d "$build/iso.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
if [[ ! -d "$build/model" ]]; then
    mkdir "$stage/model"
    PYTHONPATH="$source/gguf-py" "$airllm/.venv/bin/python" \
        "$source/convert_hf_to_gguf.py" "$weights" --outtype bf16 \
        --outfile "$stage/source.gguf"
    "$runtime/llama-quantize" "$stage/source.gguf" "$stage/quantized.gguf" Q4_K_M 12
    "$runtime/llama-gguf-split" --split-max-size 2G "$stage/quantized.gguf" "$stage/model/$model"
    mv "$stage/model" "$build/model"
    rm "$stage/source.gguf" "$stage/quantized.gguf"
fi

if [[ ! -d "$build/loop-model" ]]; then
    mkdir "$stage/loop-model"
    cp "$weights"/{config.json,generation_config.json,model.safetensors.index.json,tokenizer.json,tokenizer_config.json,merges.txt,vocab.json} "$stage/loop-model/"
    "$airllm/.venv/bin/python" - "$weights" "$stage/loop-model" <<'PY'
import sys
from airllm.utils import split_and_save_layers

split_and_save_layers(sys.argv[1], layer_shards_saving_path=sys.argv[2])
PY
    chmod a+r "$stage/loop-model/splitted_model/"*
    mv "$stage/loop-model" "$build/loop-model"
fi

docker build -t airllm-asm-live-builder "$project"
mkdir -p "$stage/tree/boot/grub" "$stage/tree/live" "$stage/tree/models" "$stage/tree/licenses" \
    "$stage/tree/airllm-loop/Qwen2.5-7B-Instruct"
docker run --rm -i \
    --mount "type=bind,src=$runtime,dst=/runtime,readonly" \
    --mount "type=bind,src=$loop_runtime,dst=/loop-runtime,readonly" \
    --mount "type=bind,src=$loop_packages,dst=/loop-packages,readonly" \
    --mount "type=bind,src=/dev/urandom,dst=/rootfs/dev/urandom,readonly" \
    --mount "type=bind,src=$stage/tree/live,dst=/out" \
    --env "BUILD_OWNER=$(id -u):$(id -g)" airllm-asm-live-builder sh -se <<'SH'
mkdir -p /rootfs/opt/airllm
cp -a /runtime/llama-server /runtime/*.so* /rootfs/opt/airllm/
mkdir -p /rootfs/opt/airllm-loop/packages
cp -a /loop-runtime/. /rootfs/opt/airllm-loop/
cp -a /loop-packages/. /rootfs/opt/airllm-loop/packages/
ln -sf /run/NetworkManager/resolv.conf /rootfs/etc/resolv.conf
printf 'airllm\n' > /rootfs/etc/hostname
printf '%s\n' '127.0.0.1 localhost' '127.0.1.1 airllm' '::1 localhost ip6-localhost ip6-loopback' > /rootfs/etc/hosts
chroot /rootfs env LD_LIBRARY_PATH=/opt/airllm /opt/airllm/llama-server --version
chroot /rootfs env PYTHONPATH=/opt/airllm-loop/packages PYTHONDONTWRITEBYTECODE=1 \
    /opt/airllm-loop/bin/python3.12 -c 'import torch; from airllm import AutoModel; print(torch.__version__)'
cp /rootfs/boot/vmlinuz-* /out/vmlinuz
cp /rootfs/boot/initrd.img-* /out/initrd.img
mksquashfs /rootfs /out/filesystem.squashfs -comp zstd -processors 6 -no-progress -e boot dev/urandom
chmod a+r /out/*
chown "$BUILD_OWNER" /out/*
SH

cp "$project/grub.cfg" "$stage/tree/boot/grub/grub.cfg"
ln "$build/model/"*.gguf "$stage/tree/models/"
cp -al "$build/loop-model/." "$stage/tree/airllm-loop/Qwen2.5-7B-Instruct/"
cp "$airllm"/{chat.py,qwen_loop.py} "$stage/tree/airllm-loop/"
cp "$source/LICENSE" "$stage/tree/licenses/llama.cpp.txt"
cp "$weights/LICENSE" "$stage/tree/licenses/Qwen2.5-7B-Instruct.txt"
grub-mkrescue -o "$stage/airllm.asm.iso" "$stage/tree" -volid AIRLLM_ASM
if [[ ! -e "$build/airllm.asm-data.dat" ]]; then
    mkdir "$stage/data"
    printf '%s\n' /home/live /etc/NetworkManager/system-connections > "$stage/data/persistence.conf"
    mkfs.ext4 -q -L airllm-data -m 0 -d "$stage/data" "$stage/airllm.asm-data.dat" 1G
    chmod 0600 "$stage/airllm.asm-data.dat"
    ln "$stage/airllm.asm-data.dat" "$build/airllm.asm-data.dat"
fi
mv "$stage/airllm.asm.iso" "$build/airllm.asm.iso"
(cd "$build" && sha256sum airllm.asm.iso > airllm.asm.iso.sha256)
