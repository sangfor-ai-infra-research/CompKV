#!/usr/bin/env bash
set -euo pipefail
mode="${1:?Usage: run_latency.sh attention|decode --output-dir PATH ...}"
shift
case "$mode" in
  attention) module=benchmarks.latency ;;
  decode) module=benchmarks.decode_latency ;;
  *) echo "Unknown benchmark: $mode" >&2; exit 2 ;;
esac
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[i]}" == --help || "${args[i]}" == -h || "${args[i]}" == --check-only ||
        "${args[i]}" == --phase=analyze || ( "${args[i]}" == --phase && "${args[i+1]:-}" == analyze ) ]]; then
    exec python -B -m "$module" "$@"
  fi
done
output=""
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[i]}" == --output-dir || "${args[i]}" == --output ]]; then output="${args[i+1]:-}"; fi
  if [[ "${args[i]}" == --output-dir=* || "${args[i]}" == --output=* ]]; then output="${args[i]#*=}"; fi
done
if [[ -z "$output" ]]; then echo "--output-dir is required" >&2; exit 2; fi
mkdir -p "$output/logs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MAX_JOBS="${MAX_JOBS:-2}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.cache/compkv/triton}"
mkdir -p "$TRITON_CACHE_DIR"
exec > >(tee -a "$output/logs/run.log") 2>&1
# Each visible GPU gets 8 distinct physical cores of its NUMA node; GPUs of one node take disjoint slots.
COMPKV_BINDINGS=$(python - "$CUDA_VISIBLE_DEVICES" <<'PY'
import re
import subprocess
import sys

lines = [re.sub(r"\x1b\[[0-9;]*m", "", line)
         for line in subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True).splitlines()]
header = lines[0].split("\t")
rows = {line.split("\t")[0]: line.split("\t") for line in lines[1:] if re.match(r"GPU\d+\t", line)}
cpu_column, node_column = header.index("CPU Affinity"), header.index("NUMA Affinity")


def expand(text):
    return {cpu for part in text.split(",") for cpu in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}


topology = [line.split(",") for line in subprocess.check_output(["lscpu", "-p=CPU,CORE,NODE"], text=True).splitlines()
            if not line.startswith("#")]
allowed = expand(re.search(r"Cpus_allowed_list:\s*(\S+)", open("/proc/self/status").read()).group(1))
bindings = []
for gpu in sys.argv[1].split(","):
    node = int(rows[f"GPU{gpu}"][node_column])
    peers = sorted(int(name[3:]) for name, row in rows.items() if row[node_column].strip() == str(node))
    usable = allowed & expand(rows[f"GPU{gpu}"][cpu_column])
    cores = {}
    for cpu, core, cpu_node in (map(int, fields) for fields in topology):
        if cpu_node == node and cpu in usable:
            cores.setdefault(core, cpu)
    first = sorted(cores.values())
    slot = peers.index(int(gpu))
    chosen = first[8 * slot:8 * slot + 8]
    if len(chosen) != 8:
        sys.exit(f"GPU{gpu}: NUMA node {node} slot {slot} has {len(chosen)} free physical cores, need 8")
    bindings.append(f"{gpu}/{node}/" + ",".join(map(str, chosen)))
print(" ".join(bindings))
PY
)
export COMPKV_BINDINGS
echo "hostname=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES bindings=$COMPKV_BINDINGS log=$output/logs/run.log"
exec python -u -m "$module" "$@"
