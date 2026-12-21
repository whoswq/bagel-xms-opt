# DF-RHF 实现入口

| 要改的内容 | 首先检查 | 容易遗漏的条件 |
|---|---|---|
| 输入和后端 | [job.cc](../../../src/scf/hf/cuda/job.cc)、[rhf_cuda.cc](../../../src/scf/hf/cuda/rhf_cuda.cc) | 内部 `_gpu` 保留。重叠矩阵和核哈密顿矩阵必须成对提供 |
| CPU 参考 | [rhf.cc](../../../src/scf/hf/rhf.cc)、[compensated_df.h](../../../src/scf/hf/compensated_df.h) | 独立记录是否启用补偿计算 |
| 积分和筛选 | [integrals.cu](../../../src/integral/cuda/integrals.cu)、[tables.py](../../../src/integral/cuda/tables.py) | 检查生成表与设备代码是否同步，保留输入的筛选阈值 |
| 白化和 J/K | [df_jk.cu](../../../src/df/cuda/df_jk.cu)、[metric.cuh](../../../src/df/cuda/metric.cuh)、[pipeline.cuh](../../../src/df/cuda/pipeline.cuh) | 分开验证度量有效子空间、张量布局和归约精度 |
| 迭代驻留 | [resident.cu](../../../src/scf/hf/cuda/resident.cu) | 核对初猜、DIIS 历史、残差与终值 |
| 交接 | [deferred_df.h](../../../src/df/deferred_df.h)、[resident_df.h](../../../src/df/cuda/resident_df.h) | 设备缓冲只能被接收一次。保留主机后备路径 |

增加选项时同步更新[参数参考](../REFERENCE.md)、[输入生成](../../../tools/gpu/inputs.py)和[测试](../../../tools/gpu/test_gpu.py)。对比时同时记录请求模式和实际执行模式。
