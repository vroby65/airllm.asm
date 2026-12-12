# Maintainer notes

This project builds a Debian AMD64 live image for QEMU/KVM and Ventoy. It bundles Qwen2.5-7B-Instruct as a Q4_K_M GGUF and as layer-split BF16 Safetensors.

- `build.sh` exports the pinned llama.cpp revision, prepares the two model formats, and packages the AirLLM environment with portable Python 3.12. It copies `chat.py` and `qwen_loop.py` from the AirLLM source directory (the bundled `loop/` directory works).
- `Dockerfile` builds the live system with Vulkan drivers and network firmware. `grub.cfg` defaults to CPU; Vulkan falls back to CPU if the service does not become healthy.
- `airllm.loop=1` selects `live/usr/local/lib/airllm/serve_loop.py`. Inference is serialized because the hooks and streamed weights are shared. `tests/check_layer_package.py` verifies pass order, logits and KV-cache behavior.
- `live/etc/default/keyboard` sets the virtual console to Italian. Check it in the guest with `sudo dumpkeys -C /dev/tty1 --keys-only`.
- The live system generates its API key under `/run/airllm/`. QEMU forwards the API only on host loopback. `airllm-info` shows connection details locally.
- `airllm-wifi` saves profiles via NetworkManager. `airllm-chat` writes transcripts to `~/Dati`. The optional ext4 persistence volume stores `/home/live` and `/etc/NetworkManager/system-connections`; do not commit or share it.

For script changes, run `shellcheck build.sh run-qemu.sh live/usr/local/bin/airllm-{serve,info,wifi}` and `grub-script-check grub.cfg`. After rebuilding, check the ISO checksum and boot both BIOS and UEFI. Verify networking and the API against a running guest. For persistence changes, test with a disposable copy of the data image and verify profiles and transcripts survive two reboots. For hardware changes, also verify Ventoy boot and the chosen backend on the target machine.

Update the English README when boot behavior, public options, paths, or verification commands change.
