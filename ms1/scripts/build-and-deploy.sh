#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-localhost/paiton-ms1:r2.4}"

echo "=== 1. Building ${IMAGE_TAG} from ${REPO_ROOT} ==="
podman build -f "${REPO_ROOT}/ms1/Containerfile" -t "${IMAGE_TAG}" "${REPO_ROOT}"

echo "=== 2. Installing R9700 COMPUTE DPM profile ==="
sudo install -m 0755 "${REPO_ROOT}/ms1/scripts/set-r9700-compute.sh" /usr/local/bin/set-r9700-compute.sh
sudo install -m 0644 "${REPO_ROOT}/ms1/systemd/r9700-compute.service" /etc/systemd/system/r9700-compute.service
sudo systemctl daemon-reload
sudo systemctl enable --now r9700-compute.service

echo "=== 3. Checking ~/.config/paiton-ms1/api.env ==="
if [ ! -f "${HOME}/.config/paiton-ms1/api.env" ]; then
    echo "ERROR: ${HOME}/.config/paiton-ms1/api.env is missing (create it with PAITON_API_KEY=... and chmod 600)." >&2
    exit 1
fi

echo "=== 4. Installing Quadlet paiton.container + HSA watchdog & restarting paiton.service ==="
mkdir -p "${HOME}/.config/containers/systemd" "${HOME}/.config/systemd/user"
if [ -f "${HOME}/.config/containers/systemd/paiton.container" ]; then
    cp -a "${HOME}/.config/containers/systemd/paiton.container" \
          "${HOME}/.config/containers/systemd/paiton.container.bak-$(date +%Y%m%d-%H%M%S)"
fi
install -m 0600 "${REPO_ROOT}/ms1/systemd/paiton.container" "${HOME}/.config/containers/systemd/paiton.container"
install -m 0644 "${REPO_ROOT}/ms1/systemd/paiton-hsa-watch.service" "${HOME}/.config/systemd/user/paiton-hsa-watch.service"
systemctl --user daemon-reload
systemctl --user enable --now paiton-hsa-watch.service
systemctl --user restart paiton.service
echo "=== 5. Waiting for health on 192.168.1.199:8000 ==="
for i in $(seq 1 180); do
    if curl -sf http://192.168.1.199:8000/health >/dev/null 2>&1; then
        echo "paiton.service is healthy after $((i * 2))s!"
        exit 0
    fi
    if ! systemctl --user is-active --quiet paiton.service; then
        echo "ERROR: paiton.service failed!" >&2
        journalctl --user -u paiton.service -n 60 --no-pager >&2
        exit 1
    fi
    sleep 2
done
echo "ERROR: Timed out waiting for /health" >&2
exit 1
