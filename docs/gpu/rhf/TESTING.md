# DF-RHF 验证

按[开发流程](../DEVELOPMENT.md)准备 CPU、CUDA 两套程序，保证它们能找到相应的库及基组。在仓库根目录运行。以下示例使用一个 MPI 进程和一张卡。

```bash
work=$(mktemp -d "$BAGEL_WORK/benchmarks/rhf.XXXXXXXX")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
python3 -B tools/gpu/inputs.py "$work/inputs"
flock "$BAGEL_WORK/.gpu0.lock" python3 -B tools/gpu/benchmark.py \
  "$BAGEL_WORK/install-cuda/bin/BAGEL" "$work/inputs/water.json" "$work/check" \
  --cpu-binary "$BAGEL_WORK/install-cpu/bin/BAGEL" --modes dense --repeat 1 --verify
```

先确认两端均收敛，再看终值和逐步算子检查。`--verify` 需要主机 DF，不能与流水线模式并用。需要测性能时另起目录，去掉验证开销并提高重复次数。修改布局时补测 `packed`、`stream`、`direct` 并核对实际模式。

若差异集中在初始密度，使用[白化分析](../../../tools/gpu/research/precision/README.md)分别检查辅助空间、列范数和对照精度。若差异在迭代中扩大，先[冻结输入](../../../tools/gpu/research/frozen_energy.py)再比较。最后按[统一标准](../VALIDATION.md)复核独立收敛的终值。
