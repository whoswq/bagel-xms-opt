# 独立诊断与研究驱动

常规基准使用[统一工具](../README.md)。本目录保留开发期使用的独立程序、生成器、兼容入口和小型测试输入。旧解析器保留当时的比较口径，仅用于复核旧版。不要把它们的退出码当作当前收录结论。

- [RHF 核验构建脚本](build.sh)和[精度复算](precision/series.py)分别检查算子和独立终值。复现论文时用 `--setup` 或启动脚本的 `BAGEL_RHF_SETUP` 指向归档中的 `reproduce/inputs/setup.json`。
- [CASSCF 固定输入检查](casscf/checks/)和 [GUGA 研究驱动](casscf/guga/)包含低显存及设备交接测试。[旧基准入口](casscf/stable/run.py)仍供旧脚本调用。
- [XMS 能量](caspt2/bench.py)、[解析响应](caspt2/response/efn.py)和 [SC-NEVPT2](nevpt2/bench.py)各自保留方法诊断。共同 Dyall 分区的[研究原型](nevpt2/invariant/)与生产逐态路径分开。
- 复核既有数据时显式指定本地目录。`BAGEL_XMS_ARCHIVE` 指向旧版 CASPT2 的 results 目录，`BAGEL_SCALE_ARCHIVE` 和 `BAGEL_OZAKI_ARCHIVE` 指向对应实验根目录。早期依赖相邻数据的分析程序在完整本地归档中运行。

编译和运行请使用新的工作目录，保护已有数据和进行中的作业。
