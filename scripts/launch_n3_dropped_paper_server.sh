#!/usr/bin/env bash
# User entry point: one tmux queue, two batches of four independent training runs.
set -euo pipefail
uav_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$uav_script_dir/dppo_server_env.sh"
cd "$uav_dppo_root"
uav_session=n3-paper
uav_socket="$uav_dppo_root/.cache/tmux.sock"
uav_python="$uav_dppo_root/.venv-dppo/bin/python"
uav_log="$UAV_DATA_ROOT/logs/n3_dropped_paper_ablation_10m/queue.log"
if [[ ${1:-} == --check-only && $# == 1 ]]; then
  exec "$uav_python" -u scripts/queue_n3_dropped_paper.py --check-only
fi
(( $# == 0 )) || { echo "Usage: $0 [--check-only]" >&2; exit 2; }
command -v tmux >/dev/null
mkdir -p -- "${uav_socket%/*}" "${uav_log%/*}"
printf -v uav_command 'cd %q && export UAV_DATA_ROOT=%q UAV_N3_GPUS=%q UAV_N3_CPUSETS=%q UAV_TORCH_THREADS=%q UAV_NUMBA_THREADS=%q && source %q && exec %q -u scripts/queue_n3_dropped_paper.py >> %q 2>&1' \
  "$uav_dppo_root" "$UAV_DATA_ROOT" "${UAV_N3_GPUS:-0,1,2,3}" \
  "${UAV_N3_CPUSETS:-0-5|6-11|12-17|18-23}" "${UAV_TORCH_THREADS:-4}" "${UAV_NUMBA_THREADS:-4}" \
  "$uav_script_dir/dppo_server_env.sh" "$uav_python" "$uav_log"
tmux -S "$uav_socket" new-session -d -s "$uav_session" "$uav_command"
echo "Queue started: $uav_session; log=$uav_log"
