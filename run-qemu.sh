#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "$0")" && pwd)
iso=$project/build/airllm.asm.iso
firmware=()
case ${1:-bios} in
    bios) ;;
    uefi)
        firmware=(
            -drive 'if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd'
            -drive 'if=pflash,format=raw,snapshot=on,file=/usr/share/OVMF/OVMF_VARS_4M.fd'
        )
        ;;
    *) echo "Uso: $0 [bios|uefi]" >&2; exit 2 ;;
esac

storage=()
if [[ -n ${AIRLLM_DATA:-} ]]; then
    test -f "$AIRLLM_DATA"
    storage=(-drive "if=virtio,format=raw,file=$AIRLLM_DATA")
fi

test -r "$iso"
port=$(python3 - "${AIRLLM_PORT:-}" <<'PY'
import socket
import sys

requested = sys.argv[1]
if requested:
    try:
        port = int(requested)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        sys.exit("AIRLLM_PORT deve indicare una porta TCP da 1 a 65535.")
    choices = (port,)
else:
    choices = (8080, 8081, 0)

for port in choices:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
            listener.listen(1)
        except OSError as error:
            if requested:
                sys.exit(f"Porta host {port} indisponibile ({error.strerror}). "
                         "Avvia senza AIRLLM_PORT per scegliere una porta libera.")
        else:
            print(listener.getsockname()[1])
            break
else:
    sys.exit("Impossibile trovare una porta host libera per l'API.")
PY
)
printf 'API QEMU su http://127.0.0.1:%s/v1\n' "$port" >&2
exec qemu-system-x86_64 -enable-kvm -cpu host -m 8G -smp 6 \
    -boot d -cdrom "$iso" "${firmware[@]}" "${storage[@]}" \
    -nic "user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:$port-:8080" \
    -display none -serial mon:stdio -no-reboot
