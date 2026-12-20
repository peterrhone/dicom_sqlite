#!/bin/bash
# Run with sudo after every reboot before training (desktop stability workaround, 2026-12-19).
set -e
nvidia-smi -pl 220
nvidia-smi -lgc 210,1500
for c in 0 1; do echo 150000000 > /sys/class/powercap/intel-rapl:0/constraint_${c}_power_limit_uw; done
cpupower frequency-set -u 4.5GHz >/dev/null
echo "GPU $(nvidia-smi --query-gpu=power.limit --format=csv,noheader), CPU max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz, RAPL $(cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw) uW"
