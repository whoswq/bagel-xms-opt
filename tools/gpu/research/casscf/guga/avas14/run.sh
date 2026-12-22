#!/usr/bin/env bash
# Rebuild the two private GPU backends and alternate independent processes.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash run.sh CUDA_BUILD TABLE14 NEW_DIR GPU_LOCK EIGHT_CORES" >&2
  exit 2
fi
av=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$av/.." && pwd)
build=$1 table=$2 out=$3 lock=$4 cores=$5
export CUDA_VISIBLE_DEVICES=0
mkdir "$out"
bash "$here/../../build.sh" "$build" "$out/control" probe
bash "$here/build.sh" "$build" "$out/control" "$out/build-stream" trial-wide+csf
bash "$here/build.sh" "$build" "$out/control" "$out/build-reuse14" trial-wide+recycle+csf
for i in 1 2 3 4 5; do
  order=(stream reuse14)
  if ((i % 2 == 0)); then order=(reuse14 stream); fi
  for v in "${order[@]}"; do
    dst="$out/$v-$i"
    if ((i==1)); then dst="$out/$v"; fi
    taskset -c "$cores" python3 -B "$av/matched.py" "$out/build-$v/probe" "$table" "$dst" --lock "$lock"
  done
done
python3 -B "$av/check.py" "$out" "$out/report.json"
