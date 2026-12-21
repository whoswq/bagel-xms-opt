# CASSCF 测试与复现

先按[开发流程](../DEVELOPMENT.md)构建带 cuSOLVER 和 GEMMul8 的 CUDA 版。下例从仓库根目录构建独立诊断程序。它输出未舍入的参考量，供审计程序使用。生产版与探针的运行时间分开报告。

```bash
work=$(mktemp -d "$BAGEL_WORK/benchmarks/water.XXXXXXXX")
bench="$PWD/tools/gpu/research/casscf/stable"
bash tools/gpu/research/build.sh "$BAGEL_WORK/builds/cuda" "$work/diag" probe
mkdir "$work/tables"
OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py \
  --norb 8 --nelec 8 --out "$work/tables/cas8.bgcsf"
taskset -c 0-3 python3 -B "$bench/run.py" "$work/diag/probe" "$work/tables" \
  "$work/runs" --cases watertz --lock "$BAGEL_WORK/.gpu0.lock"
python3 -B "$bench/audit.py" "$work/runs" "$work/report" --cases watertz
```

按本机分配调整四个核号。默认跑一份 CPU 和五份 GPU。`report/results.json` 中检查 `accuracy_ok`、`performance_ready`、`invalid` 和 `checks`。若只做一次冒烟测试，在启动和审计命令中同时加 `--repeat 1`，数值通过且复测不足时返回 2。

| 修改范围 | 最小检查 | 扩大覆盖 |
|---|---|---|
| 计划和选项 | `python3 -B tools/gpu/test_gpu.py` | [调度、内存和交接检查](../../../tools/gpu/research/casscf/checks/README.md) |
| 轨道或 CI | [同输入回放](../../../tools/gpu/research/casscf/checks/replay.py) | [完整八例](../../../tools/gpu/research/casscf/stable/README.md) |
| 活性空间或初态 | [ABCD 对照](../../../tools/gpu/research/casscf/abcd/README.md) | [SA3 快照](../../../tools/gpu/research/casscf/sa3/reproduce.md) |
| 汇总、门限或日志 | `python3 -B tools/gpu/research/casscf/stable/test_stable.py` | [历史数据复核](../STATUS.md) |

有原始实验目录时再执行 `python3 -B tools/gpu/research/casscf/data/audit.py --raw-root "$BAGEL_WORK"`。审计程序保留原来未收敛和数值超限的记录。
