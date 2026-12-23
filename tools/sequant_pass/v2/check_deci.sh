#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Verify the checked-in execution plan and CUDA kernels without a GPU.
set -euo pipefail
cd "$(dirname "$0")/../../.."
v=tools/sequant_pass/v2
generated=src/smith/caspt2/generated_v2
mkdir -p .local
tmp=$(mktemp -d .local/deci-check.XXXXXXXX)
echo "Checking derivative graphs in $tmp"
"${CXX:-c++}" -std=c++17 -I. "$v/check_gpu_cost.cc" -o "$tmp/check_gpu_cost"
"$tmp/check_gpu_cost"
if [[ "$#" -gt 0 ]]; then
  # The original deciq queue has multiple runtime branches. Use its
  # distributed typed V2 table. deci2q is still a plain SMITH queue.
  python3 -B "$v/export_dag_json.py" --queue mscaspt2_deci2q --out-dir "$tmp/dags"
  mkdir -p "$tmp/gen" "$tmp/plans"
  "$1" --v2-dir "$tmp" --gen-dir "$tmp/gen" mscaspt2_deci2q
  cmp "$tmp/gen/auto_v2_mscaspt2_deci2q.h" "$generated/auto_v2_mscaspt2_deci2q.h"
fi
"${CXX:-c++}" -std=c++17 -I. "$v/compile_deci.cc" -o "$tmp/compile_deci"
"$tmp/compile_deci" > "$tmp/deci_plan.h"
cmp "$tmp/deci_plan.h" "$generated/deci_plan.h"
python3 -B "$v/emit_deci.py" --check
echo 'Derivative plans and generated kernels match.'
