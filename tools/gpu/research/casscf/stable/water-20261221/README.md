# 水分子回归 · 2026-12-21

本轮验证开发树整理、文件检查变更和全新构建。单进程，主机核 8–11，OpenMP 和 MKL 各 4 线程，GPU 0 使用工作区的公共文件锁。单张 RTX 3090，CUDA 12.9，GCC 12，Intel MPI 与 MKL。CPU 和 CUDA 均用 `-O2 -g0 -DNDEBUG`，关闭 SMITH、ScaLAPACK，启用 OpenMP。CUDA 使用 `-arch=native -ccbin=g++-12`，链接 cuSOLVER 和 GEMMul8。独立构建目录中的启动程序为 `builds/{cpu,cuda}/src/BAGEL`。源码为本次未提交的工作区版本。

| 测试 | 输入与运行 | 结论 |
|---|---|---|
| [独立 RHF](rhf.json) | [生成的 water.json](../../../../inputs.py)，aug-cc-pVDZ，CPU 与 dense GPU 各一次，开启 `--verify` | 均为 18 步。62 项检查通过，能量差 1.748e−12 Eh |
| [联合流程](results.json) | [watertz.json](../inputs/watertz.json)，cc-pVTZ，SA5-CAS(8,8)，单份 CPU 参考和五份 GPU 复测 | 每次 15 个 RHF 步、9 个宏步、48 个微步。RHF、态能量、能隙最大绝对差分别为 2.274e−13、6.679e−13、3.268e−13 Eh |

联合流程另有[逐项差值](differences.csv)与[耗时及残差](timing.csv)。两组基组不同，分别核对各自参考值。重建命令见 [RHF](../../../../../../docs/gpu/rhf/TESTING.md) 和 [CASSCF](../../../../../../docs/gpu/casscf/TESTING.md)。集群相对路径为 `benchmarks/water.nvf6wsi7`，原始输入和日志分别在 `check/` 与 `runs/`。运行时还有其他卡在工作。本次结果用于回归，无法据此推断其他体系的速度。
