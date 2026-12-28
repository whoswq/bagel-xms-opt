# 内收缩 MRCI

标准任务将 `title=smith`、`method=mrci` 接在[多态参考](../casscf/FLOW.md)后面。需要开启 SMITH。[Smith::compute](../../../src/smith/smith.cc) 将参考轨道、态能量、CI 波函数、积分和分块信息交给[实数 MRCI::solve](../../../src/smith/mrci/MRCI.cc)。参考态可由单卡计算，以下 MRCI 队列和 Davidson 求解在 CPU 执行。

1. 对每个目标根初始化参考系数。按 bra、ket 选取密度并由 `make_sourceq` 构造源项。保留跃迁方向及各扇区排列。[SpinFreeMethod](../../../src/smith/spinfreebase.cc) 为每个态对存储完整四阶密度。即使分母按根构建，范数与残差仍需非对角四阶密度，例如 [Gamma85](../../../src/smith/mrci/MRCI_gamma.cc)。对 $r$ 个态和 $a$ 个活性轨道，主存需求可达 $O(r^2a^8)$。[队列](../../../src/smith/queue.cc)驱动生成的局部张量任务。
2. 在非正交收缩基中解 $HC=SCE$，$S$ 为范数矩阵。先将参考态送入 Davidson，再由残差和分母更新振幅。范数与 Hamiltonian 队列分别生成作用，归一化后更新投影问题。SS-SR 分母的本征基逐态独立，`update_amplitude` 在[同一态内回变换](../../../src/smith/spinfreebase_update.cpp)。只有共用本征基的 MS-MR 才能在预条件时跨态回变换。每个目标根按 $\lVert Hc_i-E_iSc_i\rVert_2/M^{1/4}$ 检验残差，$M$ 为残差张量元素数。
3. 对 $m$ 个方向，振幅、像和范数向量需要 $O(Mm)$ 存储。新增投影列为 $O(Mm)$，小矩阵求解至多为 $O(m^3)$。实际作用取决于各扇区的块尺寸和状态对数量。块存储及分布由 [Tensor](../../../src/smith/tensor.cc) 和 [Storage](../../../src/smith/storage.cc) 管理。
4. 恢复冻结核和核排斥能。按请求使用参考权重计算 +Q 及旋转修正。核对 `MRCI_PROFILE` 的迭代和作用次数、`MRCI_STATE` 的逐态残差与能量，以及 `MRCI_Q`、`MRCI_QROT` 的实际输出。未生成的修正保留缺测。

未编译 SMITH 时入口会报错。当前[基准适配器](../../../tools/gpu/bench/methods/mrci.py)仅支持能量任务，报告中单列 CPU 求解器，避免将参考态设备覆盖计入 MRCI 作用。

## 非收缩 MR-CISD

### 单重态 CSF 直接求解

[主求解器](../../../tools/gpu/research/mrci/offload.py)用同一套轨道和白化后的 DF 因子计算全 CAS 参考的单、双激发变分能量。冻结核后，允许双占空间有 $h\le 2$ 个空穴、虚空间有 $p\le 2$ 个粒子。两个限制分别施加，保留每种占据的所有单重态自旋耦合。起始列来自选定的模型态，变分空间包括整个 CAS。输出同时给出包含冻结核和核排斥常数的变分能量与 Davidson +Q 校正结果。方法只在给定初矢能到达的空间中找根。

[小型 GUGA 图](../../../tools/gpu/research/mrci/csf_graph.py)按活性轨道、空穴、粒子的顺序加上 $h+p$ 个单占位置。用 $E_{ij}$ 构造活性生成元和跨扇区矩阵。两个同类位置的空间交换算符 $E_{ij}E_{ji}-I$ 具有 $+1$ 和 $-1$ 两种本征值。按活性占据分别对角化，前者配对称轨道对，后者配反对称轨道对。轨道标号相同时仅保留前者。新增一个位置时乘相应位置数的平方根，并按交换对称性归一。每个物理 CSF 只存一个系数。全程无需行列式 CI 向量、自旋罚项和投影表。

[Hamiltonian 作用](../../../tools/gpu/research/mrci/csf.py)使用化学家记号。先并入冻结核，再将双生成元写为

$$
H=E_{\rm core}+\sum_{ps}\Big(h^{\rm core}_{ps}-\tfrac12\sum_q(pq|qs)\Big)E_{ps}
  +\tfrac12\sum_{pqrs}(pq|rs) E_{pq}E_{rs}.
$$

增加外部位置的算符排在左侧，减少位置的排在右侧。交换次序产生的对易子并入一电子项，避免截掉越过激发上限再返回的中间路径。用 $E_{ij}-2\delta_{ij}$ 表示双占空间的空穴作用。轨道对只有一个标号参与变换时才临时展开。其余轨道对保持压缩。小块直接合并轨道和自旋矩阵，大块先收缩临时数组较小的一侧。主机生成系数和精确的 CSF 对角元。NumPy 或 CuPy 执行 FP64 矩阵作用、分块 Davidson 和重正交，主机对角化小矩阵。子空间到达容量上限时保留 Ritz 向量及其像重启。逐根重新作用物理 $H$，核验残差、正交性和下文的扇区和。

### CSF 输入和复现

从仓库根目录运行 [MR-CISD +Q 主入口](../../../tools/gpu/research/mrci/__main__.py)。Python 需要 NumPy 和 SciPy，单卡另需 CuPy。共享 GUGA 图在临时目录用 C++17 编译，也可用 `BAGEL_GUGA_LIBRARY` 指定同版本的图动态库。主机 OpenMP 归约缺省按规模启用，自动模式下可回退至 NumPy。以下命令均使用新的输出路径。设置 `work` 为工作目录，`lock` 为项目的单卡锁。已有参考时直接运行第二条命令。

```bash
mod=tools.gpu.research.mrci
src=tools/gpu/research/mrci
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
flock "$lock" python3 -B -m "$mod.reference" prepare --driver "$driver" \
  --input "$src/examples/butadiene.json" --nfrozen 4 --no-archive --output "$work/ref"
flock "$lock" python3 -B -m "$mod" "$work/ref/reference.npz" "$work/ci.json" \
  --backend cuda --host-kernels openmp --progress "$work/ci.jsonl" \
  --ozaki-library "$work/libcsfgemm.so"
```

[编译参考驱动和可选乘积库](../DEVELOPMENT.md#非收缩-mr-cisd-与-q)。省略 `--ozaki-library` 时由原生 FP64 完成刷新和物理验收。全精度对照用 `--precision fp64`，同时省略该库。显式 `--backend cuda` 无法使用设备时报错。用 `--backend cpu` 强制主机，用 `--backend auto` 允许设备不可用、向量预算不足或构造算符内存不足时选用主机。

| 参考输入 | 冻结核 | 轨道 | 求解选项 |
| --- | ---: | --- | --- |
| [丁二烯](../../../tools/gpu/research/mrci/examples/butadiene.json) | 4 | SA3-CAS(4,4) | 默认三根 |
| [苯](../../../tools/gpu/research/mrci/examples/benzene.json) | 6 | SA4-CAS(6,6) | 在求解命令追加 `--follow --extra-roots 1`，在原轨道上跟踪五根 |

这两份 cc-pVDZ 输入用于独立程序，未加入常规测试集。程序不根据分子名或设备型号调整选项。跟踪、增补根和选择态平均轨道相互独立。默认上限 20 列、160 轮，逐根物理残差容差为 $10^{-9}$ Eh。结果 JSON 包含 `energy_Eh`、`gap_eV`、`plus_q_Eh`、`cas_weight`、`root_matches`、`residual` 和实际后端。+Q 能隙需对 `plus_q_Eh` 作差，沿用变分根的次序。迭代失败不写最终结果。

[参考驱动](../../../tools/gpu/research/mrci/reference.cc)接受依次排列的 molecule、hf、active_guess、casscf，示例坐标单位为 Å。保留完整主机 AO DF 块，使用 `integrals=false`、`pipeline=false`、`reuse_cas_df=false`、快速档和 `ci_basis=csf`。该驱动接受实数单重态，活性空间可低于或高于半填充，在 [CASSCF 容量检查](../casscf/CI.md#研究驱动显式选择压缩图)中选择压缩图。检查 `DIRECT_CSF det_vectors=0`、参考收敛、轨道与 CI 正交性。`--no-archive` 跳过专用参考归档，保留 NPZ 及诊断。归档只供同版受信任的研究驱动使用。

[参考转换](../../../tools/gpu/research/mrci/reference.py)输出无 pickle 的 NPZ，轨道按冻结核、其余双占、活性、外虚排列。单独求解器接受非半满活性空间，至多 10 个活性轨道，实际容量受图和内存限制。

| 必需字段 | 定义 |
| --- | --- |
| `nclosed`、`nfrozen`、`nact`、`nelec_active` | 闭壳层轨道数含冻结轨道。其余依次为冻结轨道数、活性轨道数及活性电子总数 |
| `h1`、`df` | 全 MO 的实数一电子矩阵 $(N,N)$ 和白化 DF 因子 $(N_{\mathrm{aux}},N,N)$，保留冻结核轨道 |
| `enuc` | 核排斥能，单位 Eh |
| `e_cas`、`ci` | 按能量排列的参考总能量和 BGCSF01 顺序的正交单重态列，形状分别为 $(r)$ 和 $(N_{\mathrm{CAS}},r)$ |

小空间可用[全驻留对照](../../../tools/gpu/research/mrci/csf_solve.py)核对独立的变分作用，命令为 `python3 -B -m tools.gpu.research.mrci.csf_solve reference.npz ci.json --backend cpu`。其默认上限为 72 列和 100 轮，只报告变分能量。加 `--check-dyall` 可核对[共同 Dyall 二阶分解](../nevpt2/FLOW.md#变分能与二阶对角项的差异)。

### 主机保存 Davidson 向量的单卡求解

[求解器](../../../tools/gpu/research/mrci/offload.py)读取上述 CSF 参考。保留全部活性、外部轨道及各自旋耦合，不读分子点群、轨道或根的对称性标签。对任意实数单重态输入，按轨道数、CSF 维数和可用内存选取计算块。相同粒子或空穴交换产生的正负号来自泡利原理，低对称性分子也适用。

**工作区。** [分块作用](../../../tools/gpu/research/mrci/csf_stream.py)沿一次作用中不变的轨道标号分批解包，收缩后直接加回压缩向量。小的轨道与自旋矩阵可合并，超过上限则保留两个因子。轨道对的索引表、积分、投影矩阵和当前输入输出常驻设备。相同的纯空间梯形项共用矩阵。主机建图时仍要能存放正交 MO 基四指标积分，设备至少要放下算符、单列输入输出及一个收缩块。`--workspace-mib` 控制单块临时空间，`--dense-mib` 控制单个稠密映射的 FP64 大小。两者均不代表总显存上限。

`--compact-maps` 在设备上保留大矩阵的 FP64 副本，修正时按需在当前设备转换为 FP32。临时面板使用从默认 CuPy 池借用的独立内存池。每个收缩块结束即可合并空闲片段，输入输出与长期算符不占这些片段。`scratch_pool_bytes` 已包含在默认池的统计量中。单个不变标号对应的直接输出过宽时，先完成自旋乘积，再沿输出轨道分段累加。该分段只适用于单个自旋优先项和连续输入输出。

**跨扇区的稀疏存储。** 设 $a$ 为活性轨道数，$d$ 为实际存在的扇区在交换投影前的最大自旋维数。同时启用稀疏投影和因子分解时，若双活性指标稠密数组的估计值 $8(ad)^2$ 字节同时超过分块工作区和初始可用内存的八分之一，[建图](../../../tools/gpu/research/mrci/csf.py)对改变空穴数或粒子数的项保留 CSR 格式。先按连通的生成元路径形成乘积，再对输入和输出的交换宇称作稀疏投影。只删除精确零。单卡常驻一份索引，精化与物理验收使用 FP64 数值，FP32 试探列共用这些索引。

[分块作用](../../../tools/gpu/research/mrci/csf_stream.py)按两种顺序的临时数组大小选择先做稀疏自旋乘积或先做轨道 GEMM。对角块、完整 CAS 投影、变分能和 +Q 公式保持不变。跨扇区使用 CSR 时，主机无法缓存整套边界因子，Schur 预条件改用设备投影。结果中的 `sparse_transitions` 记录选路。用 `python3 -B -m unittest tools.gpu.research.mrci.test_stream` 比较完整作用、CAS 边界与独立稠密实现，设备测试另设 `BAGEL_TEST_CUDA=1`。该选路减小算符存储，长向量和 Davidson 历史仍须通过容量检查。

**减少重复收缩。** 对共用低阶自旋空间的激发和退激发乘积，先将各输入通道投影到该空间，再统一作用轨道积分矩阵，最后分配给输出通道。不同交换符号的交叉项也保留。对涉及一个外部单占轨道 $s$ 的大粒子块，[单位置分解](../../../tools/gpu/research/mrci/csf_leg.py)用相邻的空占和双占空间消去活性生成元带来的大中间数组。令 $C_i=E_{si}$ 从空占空间进入单占空间，$D_i=E_{is}$ 从双占空间进入单占空间。在 $E_{ss}=1$ 的子空间中，对易关系给出

$ E_{ij}=\delta_{ij} I + D_iD_j^{\mathsf T} - C_j C_i^{\mathsf T}. $

据此合并活性库仑项、交换项和单电子项。`--sparse` 允许按照矩阵大小和非零比例将这些投影转成 CSR，保留每个非零元。外部轨道仍覆盖整个区间。

`--factorized` 也对大空穴块应用这一分解。在其余轨道对的交换符号固定后，合并同一单占位置上两种交换符号的贡献。`--sparse` 同时允许对共用低阶空间的交换投影使用 CSR。建图时跳过已由交换投影处理的非对角项，保留对角项用于精确预条件。二粒子和二空穴的纯轨道矩阵按交换符号折叠一次，跨自旋通道复用。CPU 选用 OpenMP 时，收集与回写直接按位置表处理，每个线程只写所属行。CPU 对共用左因子的窄矩阵还可合批。左矩阵两个维度均不小于 128、右矩阵列数小于 128 且预算能容纳至少四组时，把多组列相连后一次相乘。额外打包预算取 64 MiB 和轨道工作区八分之一中的较小值。

可选的 [CUDA 面板核](../../../tools/gpu/research/mrci/csf_cuda.py)用 `--warp-panels` 启用。普通位置表由每个线程束读一个轨道位置，再遍历自旋列。单占位置展开时融合取数与权重，回写时分两次处理有序半三角内互不重复的目标。稀疏自旋变换将连续 32 个目标的系数打包，保留所有非零元。一个线程束在多行空间数据之间复用列号和系数。短维度、超宽变换或单行非零元过多时保留原有稀疏乘积。

在 `--mixed --warp-panels` 上加 `--fast-fp32` 可让兼容的修正项在读取和自旋投影时直接形成连续列，将同一左矩阵的多个窄乘积合成宽乘积。入射和出射通道共享中间面板。合并用的持久矩阵同时受临时区预算和可用显存余量的八分之一限制。形状不合适或合并分配失败时继续用逐项乘积。此选项不改变 FP64 作用。主机旋转核按短段复用多行系数，宽历史和长行页偏移相同的块沿用原循环。

**构造自旋矩阵。** [生成元收缩](../../../tools/gpu/research/mrci/csf.py)按连接关系直接组合两个稀疏生成元。将 $L_{ao,i}R_{i,bj}$ 的非零元重排成以 $(o,j)$ 为行、$(a,b)$ 为列的矩阵，再分块乘轨道积分。$o,i,j$ 分别为末态、中间态和初态的 CSF 下标。活性指标组合数较少时保留独立的自旋与积分因子。单个活性生成元直接以稀疏形式与积分收缩。这些变换保留全部中间路径，不要求分子点群信息。

**主存和传输量。** [Davidson 迭代](../../../tools/gpu/research/mrci/csf_offload.py)在 RAM 保存基向量、对应的 $Hv$ 和精确对角元。设 $N$ 为 CSF 数，$m$ 为子空间列数，$k$ 为全 CAS 维数。两组 FP64 历史共 $16Nm$ 字节。`--host-mib` 指定建图后迭代可用的 RAM 上限，实际列数还受主机可用内存限制。空间不足时缩小 $m$，低于最低要求就报错。程序不把迭代向量写入文件。可用 `--source-policy recompute` 省去重启后保存每根参考像的 $8N$ 字节，在末轮分解时重新计算。默认 `auto` 根据可用内存决定。

`--mixed --history hv32` 将每列 $V$ 和 $r$ 个目标的像保留为 FP64，其他像先在 FP64 中扣除 $E_0 V$，再转成 FP32，其中 $E_0$ 为最低参考能。旋转、内积、残差与正交化均在 FP64 中累加。重启时对保留的辅助方向按实际存储精度更新投影。为保证能原地恢复双精度，历史共预留 $4N\max(3m+r,4\min(N,2r))$ 字节。回退时复用同一段内存，重算各目标的像，并按可用容量调整列数。`space` 与 `final_space` 分别给出初始和最终容量。`history_bytes` 不含对角元、保存的源和中转缓冲。

| 单列作用 | 主机发出 | 主机收到 |
| --- | ---: | ---: |
| 纯 CAS 初始列或重算列 | $8k$ | $8N$ |
| 一般 FP64 列及物理残差复验 | $8N$ | $8N$ |
| `--mixed` 的普通 Davidson 修正列 | $4N$ | $4N$ |

计量单位为字节。双锁页缓冲交替搬运，分配失败时改用普通主存。`--wide-transfer` 对所有列都双向传 FP64。`transfer_bytes` 和 `transfer_saved_bytes` 按向量接口累计，后者对比相同调用次数下的双向 FP64。计数不含建图上传、库内部操作和协议开销。`transfer_seconds` 含主机端拷贝、精度转换和同步。

**重启与收敛。** 底层接口默认使用 FP64。`--mixed` 只在搜索修正方向时允许 FP32 算符作用。GPU 返回去除闭壳层常数项的结果，主机按原 FP64 输入恢复该项。子空间、正交化及小矩阵求解使用 FP64。常规混合精度粗搜残差降至 $10^{-5}$ Eh 后，重新用 FP64 计算各 Ritz 向量的像，再迭代修正。投影交叉块优先采用这些像。若停滞、反对称误差超限或最终直接残差不通过，转入全 FP64。`--keep-previous` 在重启时保留上一轮 Ritz 空间中独立于当前根的方向，不增加历史容量。[OpenMP 主机代码](../../../tools/gpu/research/mrci/csf_host.cc)对长向量分块，复用缓存，一次遍历计算多个内积。`--host-kernels auto` 可回退至 NumPy。

当修正方向接近线性相关时，归一化会放大 Gram 矩阵的舍入误差。求解器检查归一化后的度量，必要时重新投影、正交化，并对新旧方向的交叉矩阵作相同变换。全精度交叉块误差超限时直接计算重叠后再次核对。若在阈值附近停滞，允许两次重建 Ritz 向量的物理像。直接残差判据不变。

**预条件。** 主入口用 `host-schur`，底层接口缺省逐 CSF 用对角元。用 `--preconditioner cas` 时，[分块预条件器](../../../tools/gpu/research/mrci/csf_implicit.py)只对全 CAS 的小块 $H_{PP}$ 对角化一次，在本征基中修正残差。此选项不增加设备传输。可选 `schur` 和 `feedback` 进一步考虑外空间 $Q$ 的反馈。令 $B=H_{QP}$，$D$ 是外空间对角预条件器，$t=D r_Q$。用 Ritz 向量的 CAS 分量 $c$ 求 $\mu=c^T H_{PP}c/(c^Tc)$，在 CAS 中用 $\mu-H_{PP}$ 的本征分母处理 $r_P+B^Tt$。仅 `feedback` 用 $t+D B z_P$ 替换外部试探向量。分母沿用 $-0.07$ Eh 的上界。两种耦合方式另报 `preconditioner_stats` 的传输、作用及耗时，反馈还需暂存一列主机向量，CPU 模式另有一列输入。各模式只改变试探向量。

**减少主机往返。** 对于 `--preconditioner host-schur`，主机只在第一次使用前从设备复制 $H_{PQ}$ 的因子。该路径适用于所有边界块均连续、无需重排且单个不变标号已覆盖完整面板的情形。因子和最大临时块的总预算不超过 256 MiB，并受历史规划后剩余的主存限制。投影与试探向量在同一端执行。任一块不满足要求时整组使用普通 `schur` 路径。两种方式都保留完整的外部空间。

**缩短粗搜历史。** `--resident-coarse` 需同时启用 `--resident-refine`。设 $r$ 为目标根数。在首次尝试前，新增整组方向会使宽度超过 $3r$ 时提前重启。可保留上一轮独立方向，整组目标以外的历史不进入短递推的投影器。按原上限规划和预留回退空间，实际触及的主存页可减少。

在粗搜重启时，连续两轮所选根都在投影能量最低的 $r$ 根中，且与整组 CAS 参考的重叠矩阵最小奇异值至少为 0.6，才考虑切换。最大残差尚未达到粗搜阈值但已不超过 0.02 Eh 时，尝试一次下述投影修正。线性残差目标为 $5\times 10^{-6}$ Eh，每根位移范数须小于 0.04。任一根失败，保留整组 Ritz 向量及其像，重建试探方向，恢复常规 Davidson。全部成功才将修正加回，在 FP64 下用实际 Gram 矩阵的 Cholesky 分解重新正交化。

进度中 `coarse_correction` 表示接下来要刷新整组像。用 `coarse_inner.refresh_residual` 检查刷新后残差。若仍高于粗搜门槛，先按常规方法扩展。末态沿用原来的完整物理验收。两次短递推各用独立的计数和拒绝原因。

**在设备上精化。** `--resident-refine` 依赖 `--mixed` 和紧凑传输。它只在高精度刷新后尝试一次[投影共轭梯度修正](../../../tools/gpu/research/mrci/csf_refine.py)。设 $X$ 的列为整组刷新的 Ritz 向量，$P_\perp=I-XX^{\mathsf T}$。对每个根求

$
P_\perp (H-E_i)P_\perp d_i=P_\perp(E_i-H)x_i.
$

求修正时先投影掉全部目标方向，同组内的自由旋转留给最后的小矩阵处理。设备保存一套 FP32 的投影向量、移位对角元以及当前根的短递推向量。内积用 FP64 累加。设 $B=H_{QP}$，$D$ 为外部对角元减 $E_i$，$S$ 在 CAS 本征基中取本征值减 $x_{i,P}$ 的 CAS Rayleigh 商。二者均以 $0.07$ Eh 为下限。修正方程采用对称的近似逆

$
M^{-1}=\operatorname{diag}(0,D^{-1})+
\begin{pmatrix} I \\ -D^{-1}B \end{pmatrix}
S^{-1}\begin{pmatrix} I & -B^{\mathsf T}D^{-1} \end{pmatrix}.
$

只有算符提供双向 CAS 边界作用时才使用反馈。否则使用分块对角预条件。精化的线性残差目标为最终容差的一半，每根位移范数须小于 0.01。各根修正通过后再一起加到主机上的 FP64 Ritz 向量。负曲率、停滞、工作区不足、修正过大或超过内层上限时，保留原刷新结果并恢复 Davidson。内层每根至多 48 步，且不超过剩余外层轮数。该线性问题在激发态上不保证正定。

令 $Y=X+d$。最后每个根仅做一次完整的物理作用，得到 $HY$。主机分两遍扫描长向量。第一遍同时移位并构造投影矩阵与度量，第二遍同步旋转、计算残差和正交性。+Q 分析所用的扇区重叠也可由 OpenMP 分块归约。主机库缺少新接口时，这些操作由 NumPy 完成。用 $Y^{\mathsf T}HY$ 和 $Y^{\mathsf T}Y$ 求小广义本征问题，把同一组系数用于 $Y$ 和 $HY$。核对投影对称性、能量改变量、全部旋转后残差与正交性，继续沿用原验收容差。可选乘积的物理检查失败时，恢复原生 FP64 求解。线性残差不能代替该检查。

对于 $r$ 根、$N$ 个 CSF，完成一批设备精化需要上传 $8N+8rN$ 字节的对角元、投影向量和初始试探向量，下载 $4rN$ 字节的修正。内层迭代只交换少量标量。上述长向量传输已计入 `transfer_bytes`，另加 `preconditioner_stats.schur_transfer_bytes` 才是包括粗搜边界操作的合计。主机的峰值仍取决于粗搜历史。粗搜与精化的短递推分别用 `coarse_inner` 和 `inner` 报告成功、拒绝及实际作用数。两阶段各完成一批时，长向量传输量按两批计算。

`--mixed --coarse-lock` 在粗搜中暂停为已达粗搜阈值的根生成修正。每轮仍计算所有残差，超限的根可再次参与，精化和最终验收对所有根采用原始容差。可选的 `--ozaki-library` 加载 [CUDA 乘积接口](../../../tools/gpu/research/mrci/csf_gemm.cu)，只在从粗搜转入精化的 Ritz 刷新中调用。它把共用左矩阵的批次拼成分块矩阵，使用 XMS 的 18 模 Ozaki II 试算、精度和速度筛选。过小或不适合打包的乘积直接使用 FP64，交叉投影异常时以物理算符重算。默认最终验证及失败后的双精度路径均绕过该接口。`refresh_gemm` 报告实际调用，适配器独立的 `work_bytes` 未包含在 CuPy 池中。

`--tune-gemm` 对更宽的形状范围试算。对重现的形状比较含打包在内的预热耗时，较慢时后续走原生乘法。原生对照使用数组乘法，避免物化广播矩阵的所有副本。`--cache-mib` 限制用于验证的设备快照大小。固定矩阵放在可复用编码的一侧。跨次调用须先按地址、形状和步长定位，再逐位比较当前输入和快照。内容变化、方向不匹配或编码工作区更换后不能沿用上次编码。

加用 `--quick-tune` 可省去同形状第二次调用时的全量原生计时。适配器仍执行首次原生数值核对。对分块批次，优先选不小于均衡宽度四分之三的整除宽度，减少新尾块形状。无法整除时，仅在尾块较小且有效列数足够的情况下缩小待核对的尾块。这样可减少短序列的启动成本，但失去按第二次实测速率剔除较慢形状的机会。普通 `--tune-gemm` 路径保留。

`--check-ozaki20` 只用于精化成功后的全空间直接验收。它为 20 模单独分配工作区、缓存和乘积校验表，不读取 18 模的编码。记录 `check_gemm` 和 `checked_gemm_vectors`。若残差超限，回到原生 FP64 路径。全精度回退和 +Q 使用的源始终不走该适配器。性能比较须标明复验路径，在同一组末态向量上另做原生 FP64 核对时单列耗时。

**跟踪目标态。** 缺省选择投影 Hamiltonian 的最低几个根。其他态可能在迭代中下降，按能量选根会丢失原来关心的态。用 `--follow` 按与输入 CAS 子空间的投影权重联合分配 Ritz 根，能差不超过 $10^{-9}$ Eh 的参考态按整组计算权重。`--extra-roots k` 可在给定轨道上对输入 CAS 列的正交补对角化，增补其中最低的 $k$ 个方向并随同求解。此选项不更新态平均轨道，所有增补根与原根一同报告。改变平均态数要重新优化参考。检查边界两侧的多电子态能量与投影，成对的简并态应一起纳入或一起排除。`reference_ids` 从零开始，增补编号从 `input_roots` 开始。进度记录中的 `ritz_indices` 给出每轮实际选用的投影根号。有限个起始方向和重叠跟踪不能证明已找齐所有更低的本征态。

所有根必须通过重新计算的物理残差和正交性检查。中间迭代能量不用于比较。按变分能排序，用 `overlap` 和 `root_matches` 核对根及简并子空间。对根 $x$，令 $p$ 为其在**整个 CAS** 上的系数，$w=p^\mathsf{T}p$，$E_P=p^\mathsf{T}H_{PP}p/w$。这里采用的 Davidson 修正为

$ E_{+Q}=E+(E-E_P)(1-w)/w. $

+Q 是能量估计，沿用变分根顺序，不参与迭代。$w<0.5$ 时标记 `plus_q_low_weight`，投影接近零时拒绝计算。下文分解变分能使用匹配到的参考态组，该投影和全 CAS 权重应分别解读。

主入口默认采用混合精度、稀疏投影、分解收缩、紧凑映射、主机 Schur 预条件、两段短递推、压缩历史和 512 MiB 收缩工作区。指定乘积库后启用快速调优、128 MiB 操作数缓存和独立 20 模验收。仅在需要拆分对照时，使用下列 `offload` 底层命令，按需开启优化。默认 `--max-space 20 --maxiter 160 --tol 1e-9`。显式指定 `cuda` 时不会转用 CPU。进度文件只记录能量、残差、参考重叠、计时和计数等小量。

```bash
mod=tools.gpu.research.mrci
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=10 flock "$lock" python3 -B -m "$mod.offload" \
  "$work/ref/reference.npz" "$work/offload.json" --backend cuda \
  --mixed --sparse --keep-previous --source-policy recompute \
  --progress "$work/iteration.jsonl"
```

测试节省内存的路径时，在上述命令中追加 `--factorized --compact-maps --history hv32 --coarse-lock`，并选用可容纳单个收缩块的 `--workspace-mib`。也可单独启用这些选项。`--history hv32`、`--coarse-lock` 和 `--ozaki-library` 依赖 `--mixed`。使用调优、编码复用或 20 模复验时还须提供该动态库。跟踪原参考态并另求一个相邻态时追加 `--follow --extra-roots 1`。需要减少大空间的传输时可追加 `--warp-panels --fast-fp32 --preconditioner host-schur --resident-refine`。粗搜也使用短递推时再加 `--resident-coarse`。测试快速调优时可用 `--ozaki-library "$BAGEL_CSF_GEMM_LIBRARY" --tune-gemm --quick-tune --cache-mib 128 --check-ozaki20`。做全 FP64 对照时同时去掉 `--mixed` 及其依赖项。可将 `BAGEL_CSF_HOST_LIBRARY` 指向用 C++17、OpenMP、`-fno-fast-math -ffp-contract=off -shared -fPIC` 编译的主机动态库。未指定时在临时目录构建。核验范围见[开发规范](../DEVELOPMENT.md#非收缩-mr-cisd-与-q)。

### 按外部扇区分解能量

对每个变分根 $x_i$ 选重叠最大的参考根及其简并伙伴组成投影 $P$，记 $z_i=Px_i$。当 $‖z_i‖²≥0.5$ 时，报告参考能量的投影加权平均和八个外部扇区 $Q_b$ 的贡献

$$
E_i=\frac{\langle z_i|H|z_i\rangle}{\lVert z_i\rVert^2}
  +\sum_b\frac{\langle z_i|H Q_b|x_i\rangle}{\lVert z_i\rVert^2}.
$$

这是按参考本征方程分解能量的恒等式。根的总 CAS 权重、各参考重叠、扇区和的闭合误差需分别检查。低权重时该项为空。比较方法见[二阶原型的两类对照](../nevpt2/FLOW.md#与非收缩基准比较)。

## 逐态非收缩 MR-ACPF 与 MR-AQCC

[能量入口](../../../tools/gpu/research/mrci/aqcc.py)沿用上面的实数单重态 NPZ、全部 CAS 组态和八个外部扇区。[Gdanitz 与 Ahlrichs 的 MR-ACPF](https://www.sciencedirect.com/science/article/abs/pii/0009261488873883) 和 [Szalay 与 Bartlett 的 MR-AQCC](https://www.sciencedirect.com/science/article/pii/000926149385670J) 通过修正相关能泛函来减小截断 CI 的尺寸广延性误差。实现依据 [COLUMBUS 2025，§3.3 式 (10)–(12)](https://doi.org/10.1021/acs.jpca.5c02047)。固定各自的输入 CAS 本征能 $e_i$。取 $P$ 为**全部 CAS**，含未选为目标根的 CAS 方向，$Q=I-P$ 涵盖有空穴或外部粒子的所有 CSF。相关电子数 $N=2(n_{\rm closed}-n_{\rm frozen})+n_{\rm active\,electrons}$。

$$
F_i(x)=\frac{x^\mathsf{T}(H-e_i I)x}{x^\mathsf{T}(P+gQ)x},\qquad g_{\rm ACPF}=\frac{2}{N},\quad g_{\rm AQCC}=1-\frac{(N-3)(N-2)}{N(N-1)}.
$$

[SymPy 生成器](../../../tools/gpu/research/mrci/aqcc_codegen.py)分别沿 $P$ 和 $Q$ 中的单个系数求导，以 $\delta_i=F_i(x_i)$ 代回，生成[权重、泛函、度量与两段对角系数](../../../tools/gpu/research/mrci/aqcc_equations.py)。Hamiltonian 作用使用已有的[分块 CSF 算符](../../../tools/gpu/research/mrci/csf_stream.py)。驻点方程为

$$
r_i=(H-e_i I)x_i-\delta_i(P+gQ)x_i=0,\qquad E_i=e_i+\delta_i.
$$

等价的外部对角移位是 $(1-g)\delta_i$。它随电子态进入求解，相关能可由正定度量下的广义本征问题直接得到。运行时无需 SymPy，也不叠加 Davidson +Q。程序共用欧氏正交的 Davidson 子空间 $V$ 和物理像 $HV$，从短 CAS 投影形成 $V^\mathsf{T}(P+gQ)V=gI+(1-g)(PV)^\mathsf{T}PV$。逐参考能求小广义本征问题，选取欧氏归一化后与对应 CAS 参考重叠最大的方向。参考能差在 $10^{-9}$ Eh 内的伙伴按整组投影选取，非零参考劈裂仍分别进入各自方程。每次重启对保留方向的小系数矩阵做 SVD，取其正交基同时变换 $V$ 和 $HV$。

结果按输入参考顺序排列，能隙相对首根。逐根新算物理 $Hx_i$ 和泛函，`residual` 是欧氏归一化后的 $\|r_i\|_2$，泛函梯度为 $2r_i/[x_i^\mathsf{T}(P+gQ)x_i]$。检查 `state_gram` 的最小本征值，拒绝线性相关的末态。不同态的算符可以不同，不能强制末态互相正交或直接用它们计算跃迁矩。[AQCC-LRT](https://doi.org/10.1039/B000224K) 的共同位移未实现。查看 `cas_weight`、`root_matches` 和 `low_overlap`，在近交叉区跟踪整个参考组及其重叠奇异值。小参考空间可能出现[逐态泛函失效](https://doi.org/10.1016/j.chemphys.2008.03.011)。残差达标只说明找到了驻点。

```bash
mod=tools.gpu.research.mrci
python3 -B -m "$mod.aqcc_codegen" --check
python3 -B -m unittest "$mod.test_aqcc" "$mod.test_pair_functionals"
BAGEL_TEST_CUDA=1 flock "$lock" python3 -B -m unittest "$mod.test_aqcc" "$mod.test_pair_functionals"
for method in acpf aqcc
do
  flock "$lock" python3 -B -m "$mod.aqcc" "$work/ref/reference.npz" \
    "$work/$method.json" --method "$method" --backend cuda --precision fp64
done
```

能量入口默认用 `--preconditioner feedback`，可选 `diagonal` 作逐分量预条件。`--preconditioner schur` 先以 $D_i=[e_i+g\delta_i-\operatorname{diag}(H_{QQ})]^{-1}$ 得到外部分量 $t=D_i r_{i,Q}$，再在完整 CAS 本征基解近似 Schur 补

$$
z_P=(\mu_i I-H_{PP})^{-1}(r_{i,P}+B^\mathsf{T}t),\quad \mu_i=\frac{(Px_i)^\mathsf{T} H_{PP}(Px_i)}{\lVert Px_i\rVert^2},\quad B=QHP.
$$

`--preconditioner feedback` 还用 $z_Q=t+D_i Bz_P$ 更新外部分量。分母均截在 $-0.07$ Eh 或以下。只在构造搜索方向时使用这些近似。两种 Schur 选项都复用已有的 CAS 边界作用，重启时按容量保留上一步的独立方向。

默认以 FP64 计算。可另选新输出路径及 `--precision mixed`，在粗搜和精化中用 FP32 产生扩展方向，仍用 FP64 存储基、投影和正交化。粗搜达到 $10^{-5}$ Eh 或停滞后，对保留的 Ritz 子空间按实际 Gram 矩阵重新正交化，以原生 FP64 重算其像并精化。精化重启后优先使用保留方向的高精度像形成交叉投影，避免新 FP32 列污染小残差。精化连续六步没有将最大残差减小至少两成时，保留已获得的子空间，以 FP64 完成剩余求解，并置 `fp64_finish=true`。最终验收均用原生 FP64。混合精度数值检查失败时完整重试 FP64，在 `precision_fallback` 中报告原因。每次尝试的迭代上限为 `--maxiter`，默认 160，`--max-space` 默认 20，`--tol` 默认 $10^{-9}$ Eh。该求解器将全部历史保存在所选后端，单卡容量由可用显存限制。显式 `--backend cuda` 时显存不足会报错，`auto` 可转主机，`cpu` 强制使用主机。求解不写出长向量。

[独立小空间检查](../../../tools/gpu/research/mrci/test_pair_functionals.py)覆盖全 GUGA 图投影后的稠密广义谱、冻结轨道、有限差分梯度、根反序、简并参考旋转和分离电子对。MR-AQCC 在该分离片段模型上仍有非零加和误差。[入口测试](../../../tools/gpu/research/mrci/test_aqcc.py)另检查生成结果、增补根、迭代与容量拒绝、损坏的低精度作用及回退。这里只支持独立研究程序的能量。
