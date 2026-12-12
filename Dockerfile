FROM debian:trixie-slim AS live

RUN sed -i 's/^Components: main$/Components: main non-free-firmware/' /etc/apt/sources.list.d/debian.sources \
    && printf '%s\n' 'deb http://deb.debian.org/debian trixie-backports non-free-firmware' > /etc/apt/sources.list.d/airllm-backports.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates console-setup curl dbus firmware-amd-graphics firmware-iwlwifi \
        firmware-mediatek/trixie-backports firmware-nvidia-graphics firmware-realtek \
        initramfs-tools iproute2 iw kmod libgomp1 libssl3t64 libvulkan1 \
        linux-image-amd64 live-boot mesa-vulkan-drivers nano network-manager \
        python3 rfkill sudo systemd-sysv wpasupplicant \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash live \
    && install -d -o live -g live -m 0700 /home/live/Dati \
    && chmod 0700 /etc/NetworkManager/system-connections \
    && printf '%s\n' exfat uas dm_mod >> /etc/initramfs-tools/modules \
    && update-initramfs -u -k all \
    && : > /etc/machine-id

COPY live/ /
RUN chmod 0440 /etc/sudoers.d/airllm \
    && chmod 0755 /usr/local/bin/airllm-* \
    && touch /etc/default/keyboard \
    && LANG=C.UTF-8 setupcon --save-only -k \
    && systemctl --root=/ enable NetworkManager.service airllm.service keyboard-setup.service

FROM debian:trixie-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends squashfs-tools \
    && rm -rf /var/lib/apt/lists/*
COPY --from=live / /rootfs/
