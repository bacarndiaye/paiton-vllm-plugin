#!/usr/bin/env bash
# Pin AMD Radeon AI PRO R9700 (PCI 1002:7551) to the COMPUTE DPM profile on ms1.
set -euo pipefail

found=0
for dev in /sys/class/drm/card*/device; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(tr '[:upper:]' '[:lower:]' < "$dev/vendor")
    device=$(tr '[:upper:]' '[:lower:]' < "$dev/device")
    if [ "$vendor" = "0x1002" ] && [ "$device" = "0x7551" ]; then
        found=1
        echo "Configuring R9700 at $dev -> DPM manual + COMPUTE (profile 5)"
        echo manual > "$dev/power_dpm_force_performance_level"
        echo 5 > "$dev/pp_power_profile_mode"
        grep -E "COMPUTE|BOOTUP_DEFAULT" "$dev/pp_power_profile_mode" || true
    fi
done

if [ "$found" -eq 0 ]; then
    echo "R9700 (1002:7551) not found under /sys/class/drm" >&2
    exit 1
fi
