# GPU 工具

单卡非收缩 MR-CISD +Q 使用 `python3 -B -m tools.gpu.research.mrci reference.npz ci.json --backend cuda`。见[参考制备与运行示例](../../docs/gpu/mrci/FLOW.md#csf-输入和复现)、[求解器](research/mrci/offload.py)和[编译与核验](../../docs/gpu/DEVELOPMENT.md#非收缩-mr-cisd-与-q)。

[统一运行入口](bench/__main__.py)支持 `list`、`prepare`、`run`、`audit`、`report` 和 `workflows`。从仓库根目录按[开发规范](../../docs/gpu/DEVELOPMENT.md)操作。输入见[标准集](../../examples/gpu/PARAMETERS.md)。选择 [Li₃ 双重态](../../docs/gpu/DEVELOPMENT.md#li3-双重态基准) 时用 `--cases li3_sa2`。

[同一参考下的 XMS 能量对照](../../examples/active_guess/README.md#用同一份参考比较两种内收缩)使用 [paired.py](research/caspt2/paired.py) 准备 SS-SR、MS-MR 两次重启并核对能量和残差。其他[研究程序](research/README.md)用于固定输入核验、复现实验和开发诊断。正式结果见[标准结果](../../docs/gpu/BENCHMARK.md)。
