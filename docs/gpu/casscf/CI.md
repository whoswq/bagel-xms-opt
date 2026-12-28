# CI 和约化密度

[CASSCF 宏迭代](FLOW.md)在固定轨道上调用 [原生 CSF 参考求解器](../../../src/ci/fci/native_csf/native_reference.h)。输入为活性一、二电子积分、激发表及初始向量。输出为 $r$ 个根的能量、向量和态平均密度。行列式求解仍由 [FCI](../../../src/ci/fci/) 提供。

[制表程序](../../../tools/csf_table/generate_bgcsf.py)按 `nspin=2S` 生成最高自旋投影的单重态或双重态表。双重态要求 $N_\alpha=N_\beta+1$。行列式维数为 $\binom{a}{N_\alpha}\binom{a}{N_\beta}$，其中 $a$ 为活性轨道数。即使两组字符串数相等，占据位和旋转符号也可能不同。[轨道旋转](../../../src/ci/fci/native_csf/ci_guess_transport.h)分别准备两套映射，只有占据数相同时才共享。CASSCF 与 XMS 共用同一张表，逐根检查参考态投影。双重态能量尚未接入无全表压缩图及解析导数。

## 表示选择

在 $N$ 个 CSF 上求 $HC=CE$。[make_cas_ci](../../../src/multi/casscf/cuda/ci/ci.cu) 接收压缩行表、CSF 与行列式之间的变换及硬件信息。[规划器](../../../src/multi/casscf/cuda/ci/plan.h)核对索引范围、连接数、根数和可用空间。

- 小空间可[装配矩阵](../../../src/multi/casscf/cuda/ci/matrix.cuh)并全对角化。实对称稠密矩阵存储为 $O(N^2)$，全谱求解为 $O(N^3)$。
- 可容纳显式稀疏矩阵时，含 $L$ 个非零元的矩阵对 $b$ 列的[乘法](../../../src/multi/casscf/cuda/ci/spmm.cuh)约需 $O(Lb)$ 次运算。积分更新后刷新数值。
- [隐式作用](../../../src/multi/casscf/cuda/ci/sigma.cuh)先将单激发生成元作用于向量，再收缩成对活性指标和逆向激发。设单激发连接数为 $K$，完整面板乘法的主要工作为 $O(Kb+Nba^4)$，中间面板为 $O(Nba^2)$。对角元保留自连接和重复目标的交叉项。占据数缓存只用于通过结构及作用检查的扩展。

## 显存预算与逐态工作区

每个几何构型在建立 CI 时查询空闲显存。[统一预算](../../../src/util/cuda/resources.h)按 `memory_fraction` 限制本阶段可用空间，并扣除已经驻留的缓冲区。日志 `CUDA_CI_ROUTE` 中的 `available`、`batched` 和 `streamed` 以字节计。`streamed=0` 表示超出逐态表示的范围。以最后一条 `selected` 和实际 `CUDA_CI` 求解计数核实执行路径。

1. 常规工作区放得下时选 `batched`。全谱、显式矩阵和隐式作用沿用原有选择条件。
2. 常规预算不足时，检查[逐态表示](../../../src/multi/casscf/cuda/ci/wide.cuh)。支持 2 至 14 个轨道、至多 14 个电子的实数单重态或双重态，根数为 1 至 3。目标 CSF 用 22 位索引，激发连接偏移用 32 位。预算计入图、单根面板、未压缩的双向投影表、全部根的 Davidson 空间与临时开销。可选占据缓存另扣 DF 预留量。
3. [预检](#压缩-guga-与容量拒绝)覆盖的任务在两种工作区都放不下时先评估压缩图。其他表示仍保留原有的主机 CI 回退。CI 与轨道部分分别记录后端。

[自旋路径](../../../src/multi/casscf/cuda/ci/paths.h)按 BGCSF01 顺序生成单激发图。程序在首次使用前逐行核对有序生成元的列号、方向和系数。`GUGA_GRAPH verified=1` 表明核对通过。[投影块](../../../src/multi/casscf/cuda/ci/blocks.h)仅在两个方向都逐项一致且节约空间时共享，否则继续使用原始 CSR。日志 `CSF_MAP` 记录选择。

逐态路径依次计算各列的 Hamiltonian 作用和各态密度，面板从 $O(Nra^2)$ 降至 $O(Na^2)$。所有根仍在同一 Davidson 子空间内求解。通过独立真残差检查后可保留少量[搜索方向](../../../src/multi/casscf/cuda/ci/history.cuh)，与初猜一起旋转，再检查正交性并重算像。Davidson 子空间参数超过 20 时退回主机求根。逐态路径不装配稠密矩阵，耦合 Schur 请求交给原有回退路径。

[主机测试](../../../tools/gpu/research/casscf/checks/check_plan.cc)覆盖预算边界和索引宽度。[固定向量检查](../../../tools/gpu/research/casscf/guga/wide/check.cu)对照原始 CSR，检查有序投影、对角元及两种 Hamiltonian 作用。[选路检查](../../../tools/gpu/research/casscf/guga/wide/check_dispatch.cc)链接生产库，以同一张表检查预算不足、表不一致、两种 GPU 布局及逐态与加权密度。诊断不计入整程计时。

## 压缩 GUGA 与容量拒绝

[CASSecond](../../../src/multi/casscf/cassecond.cc) 在分配轨道工作区前，由[容量规划器](../../../src/multi/casscf/cuda/ci/capacity.h)读取表头、末偏移和文件长度。按可用表示估算 CI 所需显存。`CUDA_CASSCF` 的 `ci_reserve_bytes` 限制[可选的 Ozaki II 打包面板](../../../src/multi/casscf/cuda/df/schedule.cuh)，余量不足时减半面板宽度或跳过打包。实际分配 CI 前按实时余量重新核查，预留量不重复扣除。主存可用量和各级 cgroup v2 余额各预留 20%，再与显式上限取小值。显存从单卡实时余额中扣除已占用预算。日志 `CUDA_CI_CAPACITY` 的大小单位均为字节。

- `standard` 优先使用原表。普通批处理或逐态布局有一种可用，且主存可容纳表、对称生成元、投影和后续密度窗口时，沿用原求解器。
- `compressed` 只在普通布局的主存或显存估算超限时考虑。缺表本身不触发切换。没有表时只能由维数给出普通表示的下界。已存在但损坏或不匹配的表仍报错。
- `reject` 表示压缩后仍超限或常规索引无法表达且没有可用替代。只读表头后即可停止，避免先加载全表。建图后再核对实际模板、最小条带、Davidson 向量和主机暂存。两阶段均保留运行时检查。容量拒绝抛出 `gpu::CapacityError`，独立程序返回退出码 1。压缩布局预算满足但请求不兼容时也拒绝执行。

普通输入的[自动压缩 CI](../../../src/multi/casscf/cuda/ci/table_free.cuh)支持 4 至 16 个偶数轨道、半填充、单重态、至多 16 个等权根。限单进程 cuSOLVER 快速档、二阶轨道优化，接受 `orbital_ah` 和 `auto`。自动模式不试用依赖行列式列向量的 Schur 步。显式重启、归档、导数和其他不兼容用途无法接收该参考态。CPU 输入仍走原求解器。

[自旋模板](../../../src/multi/casscf/cuda/ci/tiled/walk.cuh)按组态行即时重建有序生成元。一次上传后更新活性积分，拒步恢复上次接受的参考根。首步采用自旋完备的单双激发初猜，后续保留活性轨道规范以复用根。根据实测传输代价划分主机和设备上的向量及其像。低精度试探后重建投影，用 FP64 真残差判定每一根。半正则化只改变非活性与虚轨道，保留原活性基的根和平均密度交给[相邻的 XMS 能量步骤](../caspt2/FLOW.md#压缩参考态的能量计算)。

### 研究驱动显式选择压缩图

[独立参考驱动](../../../tools/gpu/research/mrci/reference.cc)用 [DirectCsfScope](../../../src/multi/casscf/cuda/ci/capacity.h)显式选择压缩图，按压缩表示预留 DF 工作空间，无需读取投影表。新建单卡单重态能量任务允许 2 至 16 个活性轨道，电子数为 2 至轨道数两倍之间的偶数。初猜以实际占据的 N/2 个轨道为基准，维数、密度部分迹和交换和使用实际电子数 N。关闭 DF 复用时，在整个轨道优化阶段给下一轮 CI 预留压缩图和 Davidson 向量的最低预算，另留 256 MiB 给轨道优化与库缓冲。压缩图的两级容量检查仍生效。预算不足、DF 路径不兼容或已有 FCI 对象时拒绝任务，防止研究入口回退到行列式展开。普通输入沿用上面的自动选择。

[维数与初猜测试](../../../tools/gpu/research/casscf/checks/check_table_free_singlet.cc)对照 Weyl 维数、单双激发子空间和自旋求和规则。轨道和电子数的可表示范围不等于可运行的最大体系，还要满足态数、活性空间初猜、内存与下游程序的限制。

通用 CI 接口仍持有电子数和串计数等元数据。驱动要求 CI 向量直接来自压缩图，验证不存在行列式振幅。[参考转换](../mrci/FLOW.md#csf-输入和复现)把 CSF 列及 MO 积分写入 NPZ。除非指定 `--no-archive`，驱动还会把原生 CSF 列与参考对象一并写入有版本号的专用归档。

## Davidson、密度和响应

初始子空间由低对角元选取，已有向量可作初猜。对 $m$ 个方向保存向量与 Hamiltonian 像，需 $O(Nm)$ 存储。投影到小矩阵后计算 Ritz 对，以 $HC_I-E_I C_I$ 生成校正。积分改变后必须重算像。

[增量 Davidson](../../../src/multi/casscf/cuda/ci/davidson.cuh) 在扩展超出容量时检查根数、待加列、QR 宽度及临时空间。允许重启时保留 Ritz 向量，加入校正并重算投影。仅在快速档中按残差和收敛进度启用 FP32 倒数预条件，末期使用双精度 Newton 校正。其余两档直接使用 FP64 除法。各档都保留双精度 Hamiltonian 作用、迭代上限和独立真残差核对。

一、二阶密度由生成元作用和 [Gram 收缩](../../../src/multi/casscf/cuda/ci/gram.cuh)得到，输出大小分别为 $a^2$、$a^4$。按态权重合并供 Fock 和轨道梯度使用。跃迁密度保留 bra、ket 顺序。[Schur 作用](../../../src/multi/casscf/cuda/ci/schur.cuh)在参考根正交补中处理 CI 响应。
