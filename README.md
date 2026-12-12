# AirLLM Live

Boot an offline Qwen2.5-7B-Instruct chat and inference server from a Debian 13 live image, in QEMU or from a Ventoy USB drive. The project includes an experimental **Loop Transformer** mode that reuses the original model weights.

[Italian documentation](README.it.md) · [Maintainer notes](agent/README.md)

## Three boot modes

| Boot menu | Backend | What it does |
| --- | --- | --- |
| **Solo CPU** (CPU only) | llama.cpp, Q4_K_M GGUF (4.4 GiB) | Default mode; no GPU required. |
| **Nitro / Vulkan** | llama.cpp, Q4_K_M GGUF | Tries the NVIDIA or AMD GPU and falls back to CPU if the server is not ready within 75 seconds. |
| **AirLLM con loop** (AirLLM with loop) | AirLLM on CPU, layer-split BF16 Safetensors (about 15 GiB) | Streams decoder layers from disk and repeats a block of six middle layers. Slower, especially from USB. |

### What the loop changes

The loop is implemented in [`loop/qwen_loop.py`](loop/qwen_loop.py), not in a separate checkpoint. Decoder layers at indices 11–16 run three times. Each pass is blended into the running hidden state with a weight of one third. The key/value cache written by the first pass is retained. The fast CPU and Vulkan modes do not apply the loop. This is an inference experiment, not a fine-tune or a claim of improved quality.

## Build the ISO

This repository ships source code, not an ISO or model weights. Building it requires internet access; the resulting live system can run offline. The reference build targets AMD64 with x86-64-v3 (including AVX2). Allow at least 55 GiB of build space plus room for Docker images and caches.

Install Docker, Git, GCC/G++, CMake, Ninja, Vulkan and OpenSSL development libraries, `glslc`, GRUB rescue tools for BIOS and UEFI, `xorriso`, `mtools`, `e2fsprogs` and `uv`. Then run from the repository root:

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
uv venv --python 3.12 loop/.venv
uv pip install --python loop/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install --python loop/.venv/bin/python -r loop/requirements.txt

loop/.venv/bin/hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir loop/Qwen2.5-7B-Instruct

./build.sh ../llama.cpp ./loop
(cd build && sha256sum -c airllm.asm.iso.sha256)
```

The build pins a llama.cpp revision and creates `build/airllm.asm.iso` and a separate persistence image. Rebuilds reuse GGUF shards in `build/model/` and BF16 layer files in `build/loop-model/`.

## Run in QEMU

```bash
./run-qemu.sh         # BIOS
./run-qemu.sh uefi    # UEFI (requires OVMF)
```

The launcher uses QEMU/KVM on an x86-64-v3 host, with 8 GiB of guest RAM and six virtual CPUs. It prints the host URL and forwards the API only on localhost. It tries port 8080, then 8081, then another free port. Set `AIRLLM_PORT` to request a specific port.

## Boot from Ventoy

Copy `build/airllm.asm.iso` to a Ventoy data partition that supports files larger than 4 GiB. Boot in UEFI mode with Secure Boot disabled for this GRUB image. Leave the USB drive connected while the live system is running. Ethernet uses DHCP. The live console defaults to an Italian keyboard layout; this repository's English documentation does not change it.

- `airllm-chat` starts the local chat and saves conversations as Markdown under `~/Dati`. Press Ctrl+D to leave.
- `airllm-info` shows the service address, current API key and persistence status.
- `airllm-wifi` opens Wi-Fi setup.

To retain chats and Wi-Fi profiles across boots, copy `build/airllm.asm-data.dat` to the USB data partition and use [the supplied Ventoy persistence configuration](ventoy/ventoy.json). Keep that data file private: it can contain saved Wi-Fi passwords. In QEMU, use:

```bash
AIRLLM_DATA=build/airllm.asm-data.dat ./run-qemu.sh uefi
```

## Use the local API

All modes provide OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions`, including streaming. The fast llama.cpp modes also expose `POST /v1/responses` and Anthropic-compatible `POST /v1/messages` and `POST /v1/messages/count_tokens`. Tool calls describe actions for the client to handle; the server does not run the tools.

Use the address shown by `airllm-info` on a USB boot, or the URL printed by the QEMU launcher. The service uses plain HTTP; keep it on a trusted network.

```bash
read -rsp 'API key: ' AIRLLM_KEY; echo
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $AIRLLM_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-7b-instruct","messages":[{"role":"user","content":"Explain what an ISO image is in two sentences."}]}'
```

## Test

```bash
python3 -m unittest discover -s tests -p test_chat.py -v
loop/.venv/bin/python tests/check_layer_package.py ./loop
```

The layer check uses a tiny model to verify pass order, logits and KV-cache behavior without loading the 7B checkpoint. For live API integration tests, boot the ISO, export `AIRLLM_KEY`, set `AIRLLM_URL` if needed, and run `python3 -m unittest discover -s tests -v`.

## Upstream projects

[AirLLM](https://github.com/lyogavin/airllm) streams model layers; [llama.cpp](https://github.com/ggml-org/llama.cpp) provides the fast backend; [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) supplies the model. The built ISO retains the model and llama.cpp license texts under `/licenses` and AirLLM's license in its Python package metadata.
