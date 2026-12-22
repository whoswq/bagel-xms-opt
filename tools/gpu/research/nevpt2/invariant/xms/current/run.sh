#!/usr/bin/env bash
# Fixed-reference XMS-only timing. No Python is needed on the execution host.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
out=$1
warm=$2
threads=$3
shift 3
[[ "$warm" =~ ^[1-9][0-9]?$ && "$threads" =~ ^[1-9][0-9]?$ ]]
mkdir "$out"
out=$(cd "$out" && pwd)
if [[ $# == 0 ]]; then set -- lih water h2co h2co8; fi
export LD_LIBRARY_PATH="$root/lib:${LD_LIBRARY_PATH:-}"
export MKL_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export BAGEL_NUM_THREADS="$threads" MKL_ENABLE_INSTRUCTIONS=AVX2
export I_MPI_FABRICS=shm I_MPI_PIN=0 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
ldd -r "$root/probe" >"$out/ldd.log" 2>&1
if grep -qE 'not found|undefined symbol' "$out/ldd.log"; then cat "$out/ldd.log"; exit 2; fi
grep -m1 'model name' /proc/cpuinfo >"$out/host.log"
grep 'Cpus_allowed_list' /proc/self/status >>"$out/host.log"
echo "threads=$threads warm=$warm" >>"$out/host.log"
printf 'case\tmode\tfirst_s\twarm_median_s\tE0_Eh\tE1_Eh\tgap_Eh\tmax_abs_Eh\tmax_residual\tgpu_steps\titers\tcuda_stages\tchecks\tabs_fallback\n' >"$out/results.tsv"
rc=0
for name in "$@"; do
  case "$name" in lih|water|h2co|h2co8) ;; *) exit 2 ;; esac
  cd "$root/$name"
  read -r e0 e1 < expected
  for mode in ${MODES:-cpu cpu-csf gpu-det gpu-csf audit-csf}; do
    case "$mode" in
      cpu|cpu-csf) device="" ;;
      gpu-det|gpu-csf|audit-csf)
        device=${CUDA_VISIBLE_DEVICES:-0}
        if [[ "$device" == *,* || "$device" == -1 ]]; then echo "Expose exactly one GPU" >&2; exit 2; fi
        ;;
      *) exit 2 ;;
    esac
    count=$((warm + 1))
    if [[ "$mode" == audit-csf ]]; then count=1; fi
    log="$out/$name-$mode.log"
    if ! CUDA_VISIBLE_DEVICES="$device" "$root/probe" ref "$mode.json" "$count" "$e0" "$e1" >"$log" 2>&1; then
      echo "Error in $name $mode, see $log" >&2
      tail -16 "$log" >&2
      rc=1
      continue
    fi
    if ! awk -v name="$name" -v mode="$mode" -v count="$count" -v nth="$threads" '
    function get(key,i) {
      for(i=2; i<=NF; ++i) if(index($i,key "=")==1) return substr($i,length(key)+2)
      return ""
    }
    /using [0-9]+ threads per process/ { if ($3+0==nth) threaded=1 }
    /^XMS_DEVICE / { if(get("visible")+0==1) device=1 }
    /^XMS_RESULT / {
      if (get("sample")+0 != n || get("seconds")+0 <= 0) bad=1
      if (!n) first=get("seconds"); else arr[n]=get("seconds")+0
      ++n
      a=get("E0"); b=get("E1"); g=get("gap")
      if (get("max_abs_Eh")+0 > err) err=get("max_abs_Eh")+0
    }
    /^CASPT2_STATE / {
      states[get("state")]++
      r=get("residual")+0
      if (r>res) res=r
      if (get("converged") != 1 || r<0 || r>=1e-10) bad=1
      gpu+=get("gpu_steps")+0; it+=get("iters")+0
    }
    /^CASPT2_GPU_/ {
      if(get("backend")=="cuda" || get("solved")+0>0) stages++
      if(get("failed")+0>0 || get("reason")=="verification" || get("reason")=="nonfinite") bad=1
      checks+=get("checked")+0; fallback+=get("abs_fallback")+0
    }
    /EXCEPTION|Convergence not reached|XMS_ERROR/ {bad=1}
    END {
      if(!threaded || bad || n!=count || states["0"]!=count || states["1"]!=count || err>1e-9) exit 1
      if (mode !~ /^cpu/ && (!device || !(gpu || stages))) exit 1
      if (mode ~ /^cpu/ && (gpu || stages)) exit 1
      for(i=1;i<n;++i) for(j=i+1;j<n;++j) if(arr[i]>arr[j]) { q=arr[i]; arr[i]=arr[j]; arr[j]=q }
      med=n==1 ? "NA" : sprintf("%.9g",.5*(arr[int(n/2)]+arr[int((n+1)/2)]))
      printf "%s\t%s\t%.9g\t%s\t%s\t%s\t%s\t%.9g\t%.9g\t%d\t%d\t%d\t%d\t%d\n",name,mode,first,med,a,b,g,err,res,gpu,it,stages,checks,fallback
    }' "$log" >>"$out/results.tsv"; then
      echo "Unverified $name $mode, see $log" >&2
      rc=1
      continue
    fi
    tail -1 "$out/results.tsv"
  done
done
exit "$rc"
