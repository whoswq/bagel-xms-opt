# CASPT2

现有 GPU 工作覆盖 CASSCF 参考波函数。XMS-CASPT2 的后续能量、梯度和非绝热耦合仍依赖 CPU 实现，入口见 [SMITH](../../../src/smith/) 和 [grad](../../../src/grad/)。完整流程需要启用 SMITH 的构建。

[多参考微扰生成器](../../../tools/sequant_pass/mrpt/README.md)与 [NEVPT2](../nevpt2/README.md) 共用无自旋正规序展开。离线检查覆盖 Gamma92 及源项、范数和残差三条队列。已在 fulvene 的同一归档上对照 SMITH 原始队列和 V2 队列，三态能量与三组能隙的最大偏差均为 1.71×10⁻¹³ Eh，见[交叉验证](../../../tools/gpu/research/nevpt2/README.md)。分子计算仍使用现有生产队列，离线生成的联合队列尚未接入迭代求解器。

从旧归档载入行列式时，现按两个自旋空间重建行列式总数和压缩标志，避免按默认长度分配批量密度矩阵工作区。归档格式保持不变。

[噁唑实验](../../../tools/gpu/research/casscf/archive/oxazole.md)使用 [SA8-CAS(12,10) 输入](../../../examples/xms_opt/02_large_cas_efn_native_csf.json)，比较 8 态能量、S₁ 梯度和 S₀–S₁ 非绝热耦合。运行入口为 [oxazole.sh](../../../tools/gpu/research/casscf/oxazole.sh)，`--energy` 仅测 CASSCF。全程计时包含多个阶段，须分开报告参考态与微扰计算。

开发独立 GPU 算子前，先固定 CASSCF 轨道、根序、态平均和 PT2 参数，保存 CPU 张量布局、峰值内存和阶段计时。对照[CPU 参数](../../xms-opt/JSON_REFERENCE.md)与[验收规范](../VALIDATION.md)，逐项检查终值、能隙和各原子的完整向量。
