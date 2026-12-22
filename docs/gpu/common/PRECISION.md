# GPU 算术选择

全局请求 `"gpu":{"enabled":true,"precision":"fp64"}` 对继承的设备阶段使用原生双精度。局部可在 `casscf_opt.gpu`、`smith_opt` 或 `nevpt2_opt` 指定 `precision`，显式局部模式优先。默认 `fast` 允许已支持的快速算法，具体选择仍受构建、规模和资源约束。数值差异的解释见[开发规范](../DEVELOPMENT.md)。

| 阶段 | 快速模式 | FP64 与保护 |
| --- | --- | --- |
| [RHF](../rhf/DF.md) | 自动流水线沿用标准输入的参考度量和 20 模设置。显式旧模式的度量与交换字段缺省分别为 18 和 14，白化内核可固定为 18 | 禁用 Ozaki II、混合更新和自适应 SCF。无驻留流水线时用原生 J/K 与主机迭代 |
| [CASSCF](../casscf/ORBITAL.md) | 符合布局时用 18 模保护乘积及 13 模试探。自适应开关分别控制轨道、Davidson 和 Schur | [CasGpuOptions](../../../src/multi/casscf/cuda/options.h) 关闭全部低精度试探。Davidson 使用双精度除法，不用 FP32 倒数初值 |
| [K2ext](../caspt2/FLOW.md) | `smith_opt.ozaki` 缺省 `off`，可选 `auto` 或 `check` | 普通面板、对角和不兼容形状保留 FP64 |
| [NEVPT2](../nevpt2/FLOW.md) | `nevpt2_opt.ozaki` 支持 `off`、`auto`、`prefer`，有 GEMMul8 的继承式 CUDA 路径默认试选 | 严格模式禁用 Gram 分解及不兼容的变换复用 |
| [解析响应](../caspt2/RESPONSE.md) | FP64 融合与输入复用 | 保留主机积分导数及真残差保护 |

两种微扰的 `ozaki_moduli` 取 12 至 20，缺省 18。固定布局内核只处理其支持的模数。尺寸、指数范围或工作区不合适时改用兼容实现。按实际调用计数和日志中的模数解释结果，输入字段不代表每个算子的算术。新模数组合和低精度算法须经实测及负责人确认才能设为默认。
