# 实现范围

| 模块 | CPU | 单卡覆盖 | 实现入口 |
| --- | --- | --- | --- |
| 密度拟合 | 支持 | 分子球谐基，积分、度量、白化及压缩 | [DF](rhf/DF.md) |
| RHF | 支持 | 闭壳层，J/K 及可选驻留 SCF | [RHF](rhf/FLOW.md) |
| AVAS | 支持 | 主机选轨，复用 RHF 数据 | [选轨](active_guess/FLOW.md) |
| CASSCF | 支持 | 实数单重态二阶优化，[批处理或逐态 CI](casscf/CI.md)、密度和轨道作用 | [CASSCF](casscf/FLOW.md) |
| XMS-CASPT2 | 需 SMITH | 实数 DF、RDM、分母、部分 SS-SR 求解、V2 密度和 CI 导数共享乘积、按实测吞吐与显存分段、跨目标 CSF 投影 | [CASPT2](caspt2/FLOW.md) |
| 解析梯度与导数耦合 | 支持 | Y 密度、Z 的 DF 预收缩与 CSF 作用、球谐三中心积分导数和收缩 | [参考态](casscf/RESPONSE.md) · [微扰](caspt2/RESPONSE.md) |
| SC-NEVPT2 | 支持 | 逐态投影、Gram 及五个外部扇区 | [NEVPT2](nevpt2/FLOW.md) |
| MRCI | 需 SMITH | 可加速前置参考态，MRCI 仍在主机 | [MRCI](mrci/FLOW.md) |

[精度配置](common/PRECISION.md)统一使用 `fast`、`accurate` 或 `fp64`。实际后端以本次日志为准。研究驱动的覆盖范围随[标准输入](../../examples/gpu/PARAMETERS.md)说明。
