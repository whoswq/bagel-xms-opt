# CASSCF 实现索引

| 开发任务 | 代码入口 | 修改后优先核对 |
|---|---|---|
| 预算和调度 | [plan.h](../../../src/multi/casscf/cuda/plan.h)、[ci/plan.h](../../../src/multi/casscf/cuda/ci/plan.h) | 预算不足、尺寸边界、实际路径 |
| 常驻数据和 DF 收缩 | [resident.cuh](../../../src/multi/casscf/cuda/resident.cuh)、[df](../../../src/multi/casscf/cuda/df/) | 缓存有效期、正反变换、积分完整范数 |
| 轨道微迭代 | [orbital](../../../src/multi/casscf/cuda/orbital/)、[共享 RFO](../../../src/casopt/projected_rfo.h) | 用相同向量核对 Hessian 作用、残差和拒步 |
| CI 求解 | [ci.cu](../../../src/multi/casscf/cuda/ci/ci.cu)、[Davidson](../../../src/multi/casscf/cuda/ci/davidson.cuh)、[预条件](../../../src/multi/casscf/cuda/ci/precondition.h) | 根数、残差、重启、作用向量数与回退 |
| 响应和分母 | [Schur](../../../src/multi/casscf/cuda/ci/schur.cuh)、[denominator](../../../src/multi/casscf/cuda/ci/denominator.cuh) | 空间截断、峰值内存和收敛轨迹 |
| 整数分解与低精度试探 | [ozaki](../../../src/multi/casscf/cuda/ozaki/)、[共享算术](../../../src/gpu/) | 编码范围、保护回退与最终 FP64 对照 |

检查 `CUDA_CI_PLAN` 与 `CUDA_CI` 输出。Davidson、稠密求解及隐式表示各有适用条件。保留数值检查、重启和回退。改变计划后同时跑[调度单测和端到端测试](TESTING.md)。
