# 功能与验证状态

更新于 2026-12-22。单卡 DF-RHF 和态平均 DF-CASSCF 已能从分子输入运行至收敛。**八例新测的 492 项正式终值及 33 次活性积分完整张量核验全部通过。** 原始数据中四苯乙烯的三次失败保留在下方。

## 多态 NEVPT2 研究原型

2026-12-22。[论文及复算入口](../../papers/spin-scalar-dyall/README.md)统一为共同 Dyall 分区的自旋标量 Krylov 二阶和固定投影三阶扩展。三图五表包括两套参照下的交点和单线程成本。原始 34 个匹配点的能隙取逐点绝对变化再平均，取消三阶收缩为 0.0085 mEh，二阶加三阶项为 1.036 mEh。离线复算 72 对能量、64 组汇总、两基组交点、MR-CISD 及配对计时均与记录一致。源码包独立编译通过。旧稿的图表生成程序归到[历史说明](../../tools/gpu/research/nevpt2/invariant/HISTORY.md#历史计算与旧图)。

本机重编[三阶稀疏核](../../tools/gpu/research/nevpt2/invariant/cubic/README.md#复算和依赖)，复算矩阵展开、片段与旋转检验。二、三阶展开差分别低于 2.4e−16、2.6e−18 Eh。前向和伴随共核对 38 个梯度、28 个耦合分子、28 个导数耦合和 9 个简并块原子矢量，全部通过，4 个梯度使用绝对门限。导数耦合最大矢量差 3.69e−13 bohr⁻¹ 以下。H₃ 的交点与闭环记录逐项复现。薄 QR 等价性、六组二阶算子与性质复算通过。

[参考归档整理](../../tools/gpu/research/nevpt2/invariant/torsion/REFERENCE.md#归档和程序复核)合并 Molden 解析、归档读取和 CAS 重建。固定 30 份归档的 89 个 CAS 态能、88 个能隙及 90 个数组逐项相同。21 组刚性参考的 378 个态能和 378 个能隙未变。从 RHF 重新计算 CAS(2,2) 仍在 90° 有 3 个 XMS 态能和 3 个能隙超限，最大能隙差 1.199 μEh。此轮仅用本机 CPU。

2026-12-22。[乙烯二阶复杂度与配对计时](../../tools/gpu/research/nevpt2/invariant/performance/scaling/README.md)涵盖五个基组、四个额外活性空间和三个 cc-pVDZ 交点。CPU 能量求解器按根薄 QR 消去无驱动的辅助方向。三个交点的五次中位数为二阶 46.83–47.57 ms、XMS 38.22–38.46 ms，均含各自的积分变换。固定几何的 CAS(4,3)/cc-pVTZ 从 862.60 降至 325.06 ms，XMS 为 175.50 ms。压缩前后各核对 216 个态能、216 个能隙，全部通过。原有六例的 78 项算子与诊断均通过，一项依靠绝对门限。CAS(8,8) 初次 200 步未收敛，增大步数上限后在第 323 步达到原门限。本次未测 GPU、导数或整程。三阶能隙公共项只做计数和小基组验证。

2026-12-22。[乙烯 cc-pVDZ 六个构型上的 MR-CISD 计算](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/mrci/README.md)在共同 SA3(4,3) 和逐态优化 (2,2) 轨道上都给出 84.00° 至 84.92° 的能序反转区间。用两套参照在 XMS、二阶、三阶各自的交点上得到 0.283 / 0.043 / 0.023 和 0.255 / 0.012 / 0.055 eV。高阶校正会改变二阶与三阶的排序。共同轨道从键维数 600 到 1200 有 3/6 态能和 3/3 能差超限，1200 到 1800 全部通过，最大能差变化 1.91e−12 Eh 以下。逐态 600 到 1200 全部通过。84° 独立复算 7 个总能、7 个能差均通过。均为 CPU，完整空间 DMRG 尚未收敛。

2026-12-22。[乙烯 cc-pVDZ 交点对照](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/README.md)在相同的三态参考和扭转锥化切面上分别定位了 XMS、二阶和三阶 Dyall 的零点。CAS(4,3) 的锥化角依次为 88.86153°、84.91891°、83.82195°。XMS 与三阶预测结构对齐后 RMSD 为 0.0324 Å，在对方结构上的能隙为 0.319 和 0.302 eV。CAS(2,2) 的相对顺序不同。[六个交点](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/summary.csv)均有两个独立开口方向。168 组计算的 XMS 整程与重启各核验 504 个态能和 504 个能隙，均通过且无绝对门限回退。CAS(4,3) 单线程三阶复用索引后需 4.29 秒。这一轮只比较两法的差异，后续增加的同基组 MR-CISD 核验见上。

2026-12-22。[先用全电子 FCI 定位的乙烯交点](../../tools/gpu/research/nevpt2/invariant/torsion/ci/fci.xyz)位于 STO-3G 拟合哈密顿量的二维切面上，两个能隙斜率为 0.18132、0.20652 Eh/rad，第三单重态高 0.19311 Eh。CAS(4,3) 二阶、三阶与 XMS 在该结构给出 5.075、0.210、4.406 mEh。三者各自预测的角度偏差为 −1.411°、+0.065°、+1.251°，反算 FCI 能隙为 4.455、0.206、3.964 mEh。[反向复算与斜率](../../tools/gpu/research/nevpt2/invariant/torsion/ci/summary.csv)同时覆盖 CAS(2,2)。独立随机初猜 FCI 的三个态能和三个能隙通过。交点与局部扫描的两套参考共 166 组，XMS 整程与重启各核对 498 个态能和 498 个能隙，failed 和 abs_fallback 均为零。未优化交叉缝最低点。

[乙烯刚性扭转](../../tools/gpu/research/nevpt2/invariant/torsion/README.md)用 STO-3G 与 cc-pVDZ-JKFIT，七点各求四个单重态，16 电子、14 轨道，未冻结碳 1s。最大真残差 3.83e−10 Eh。CAS(2,2) 在 0° 遗漏 S₁，在 15° 的最小覆盖权重为 0.479。其余五点三阶与 XMS 的能隙 MAE 为 2.135、3.311 mEh。事后 CAS(4,3) 七点均覆盖前两根，三阶总能逐点更准，能隙 MAE 为 2.850、1.976 mEh。90° 的 CAS(2,2) XMS 归档与整程复算有 3 个态能、3 个能隙超限，最大相差 1.167 μEh。

[三阶稀疏核复算](../../tools/gpu/research/nevpt2/invariant/torsion/sparse.json)覆盖这两套参考和 CAS(4,4) 诊断。态能、能隙、矩阵各 63 项，failed 和 abs_fallback 均为零。CAS(4,3) 单线程复用索引后七点中位耗时 0.259 秒，稠密版 2.995 秒。此次单卡 H20 测试无空闲设备，已撤回。

[更新的论文](../../papers/spin-scalar-dyall/README.md)将现有自旋标量收缩推进到三阶。[固定参考对照](../../tools/gpu/research/nevpt2/invariant/cubic/README.md)中，二阶、三阶和 XMS 的能隙 MAE 在原始 34 个匹配点为 2.232、1.457、2.303 mEh，在[另三个体系](../../tools/gpu/research/nevpt2/invariant/fci_set/transfer/README.md)的 11 个匹配点为 6.203、4.668、6.306 mEh。原始 35 点的二阶态能全部以 XMS 更准。三阶在 34 个匹配点的 68 个态能中有 64 个更接近 FCI，但保留缺态水后能隙 RMSE 高于 XMS。原 CAS(4,4) 的 H₆ 和 NH₃ 十个能隙均以 XMS 更准。

[同一批几何改用 CAS(6,6)](../../tools/gpu/research/nevpt2/invariant/cubic/results/valence.json)后，三阶在这十点均优于同参考 XMS。H₆ 能隙 MAE 为 2.316 / 3.353 mEh，仍高于原 XMS 的 1.008。NH₃ 为 0.530 / 2.306 mEh。两组属于事后检查。为处理 NH₃ 的零虚轨道，修正 CPU CASSCF 对空矩阵的运算及末步对角化。[重算原 35 点](../../tools/gpu/research/nevpt2/invariant/cubic/results/reference_check.json)的 35 个 RHF 能量、140 个 CAS 和 XMS 态能及 70 个能隙与原记录逐项相同。

[三阶伴随导数](../../tools/gpu/research/nevpt2/invariant/cubic/results/duality.json)的 103 组三分量均通过正向复算，首次四个梯度用绝对门限，[重算](../../tools/gpu/research/nevpt2/invariant/cubic/results/duality_repeat.json)五个。LiH、H₄ 的十个方向中，三阶相对 FCI 的能隙导数和 NAC 幅值各有九个优于 XMS。[带外场 H₃](../../tools/gpu/research/nevpt2/invariant/cubic/results/cone.json)最内侧同点 NAC 矢量相对误差仍为 30.05%。[乙烯 47 点](../../tools/gpu/research/nevpt2/invariant/cubic/results/ethylene.json)的三阶交点距 XMS 交点 0.11885 rad，[解析分支平面](../../tools/gpu/research/nevpt2/invariant/cubic/results/ethylene_plane.json)投影到两个角度的斜率与拟合相对差小于 8×10⁻⁶。缺少此处的精确参照。

[三阶稀疏 CPU 核](../../tools/gpu/research/nevpt2/invariant/cubic/results/sparse_check.json)通过 155 个态能、79 个能隙、219 个算符或矩阵和 37 组响应矢量检查，无绝对门限回退。乙烯交点单核复用索引后从 8.262 降至 0.639 秒，首次建表 5.464 秒。[同轮 XMS](../../tools/gpu/research/nevpt2/invariant/cubic/results/sparse_cost.json)的 Smith 求解为 0.021 秒。两者起算边界不同，均未含参考优化。

[单卡稠密外部作用](../../tools/gpu/research/nevpt2/invariant/cubic/results/device.json)在另一乙烯几何上复用索引后，外部作用由 Xeon 8575C 单线程的 17.376 秒降至一张 H20 的 0.414 秒。八个输入共检查 17 个态能、10 个能隙和 24 组作用或矩阵，均通过，无绝对门限回退。水的三阶总时间从 15.87 增至 17.72 毫秒。稀疏 CUDA 对照未分配到设备，已撤回，无实机结果。

### 二阶参照

[自旋标量 Krylov 收缩](../../tools/gpu/research/nevpt2/invariant/scalar/README.md)在分区一致且保留全部局域根对时保持自旋耦合片段的能量可加性。两个无相互作用的 H₃ 片段在单重及三重态的最大偏差为 1.83×10⁻¹⁴ Eh。[解析梯度与导数耦合](../../tools/gpu/research/nevpt2/invariant/analytic/README.md)已覆盖等权实轨道 SA-CASSCF 的轨道、CI 和一阶外部振幅响应。用 LiH、水及乙烯方向导数核对，仍限小空间 CPU。[乙烯和苯的切片](../../tools/gpu/research/nevpt2/invariant/xms/intersections/README.md)在非收缩、自旋标量收缩和 XMS 各自的交点检出两个线性劈裂方向，尚未优化最低能量交叉点。

[本轮重编与同卡对照](../../tools/gpu/research/nevpt2/invariant/performance/README.md)使用最新修改源代码的提交 `97f0dc4`，两边在主机内存交接参考。单张 H20 上，甲醛 SA2(8,8) 的自旋标量微扰和 XMS-CASPT2 在连续调用时分别用 80.51 和 230.30 ms。计入主机 RHF 和 CASSCF 的整程为 2.598 和 2.722 s，独立进程为 4.533 和 4.428 s。固定积分的五个空间共 10 个态能、5 个能隙均通过 CPU 和 GPU 核对。95 组矩阵及诊断有 3 组靠绝对门限通过。另测 CASCI(10,10) 单卡固定积分求解 0.664 s，未得到十轨道整程。

[早期共享收缩的成本和复算](../../tools/gpu/research/nevpt2/invariant/HISTORY.md)单独保留。该近似存在[低自旋解离反例](../../tools/gpu/research/nevpt2/invariant/audit/README.md)。正式的逐态 SC-NEVPT2 输入不变。

## GUGA 单卡原型

2026-12-22。[未取代 DPP 平行二聚体的连续 GPU CASSCF](../../tools/gpu/research/casscf/guga/dpp16/FULL.md)在单张 24 GiB 卡上从 RHF、AVAS 算到 SA5-CAS(16,16)/cc-pVDZ 收敛。45 个宏步、394 个微步、零拒步，五态均值 −976.396592688109 Eh，最大 CI 残差 RMS 4.85×10⁻¹²，轨道梯度 RMS 4.36×10⁻¹³。CASSCF 10,730 秒，显存采样最高 21.52 GiB，主机作用域峰值 38.78 GB。连续运行用一次精度切换。后续四组固定轨道的两次切换和新投影将 CI 与密度时间缩短 38.5% 至 50.1%，含收紧门限的对照。另一次单卡研究作业叠加常驻进程和面板复用，前 14 步累计从 3,459.62 降到 2,403.69 秒。尚无组合方案的整程结论。

2026-12-22。[五态 CAS(16,16) 的主机缓存与带宽调度](../../tools/gpu/research/casscf/guga/dpp16/SCHEDULING.md)按可用内存、锁页额度和实测链路选择 Q、HQ 常驻列数。合并重启复用和 Ozaki II 密度试选后，两组单卡 CI 与密度耗时从 511.75、530.03 秒降至 422.33、435.57 秒。各一次，显存采样约 21.66 GiB，两作业 RSS 合计最高采样 58.25 GB，共享 80 GB 硬额度。早期一次独立核验失败已保留，重正交化后两组均通过。此轮仅测固定轨道，连续轨道结果见上文。

2026-12-22。[未取代 DPP 平行二聚体的单卡试算](../../tools/gpu/research/casscf/guga/dpp16/README.md)在一张 24 GiB 卡上分段完成 SA5-CAS(16,16)/cc-pVDZ 的两次五根 CI、密度计算与轨道更新。首步 30 列满 100 轮未收敛，主机缓存扩至 75 列后 39 轮收敛。第二步两种设置均通过 FP64 残差复核，30 列含密度快约 21 秒。两张卡的独立作业各限 48 和 16 GB，合计 RSS 最高采样 34.31 GB。此轮限于两步，跨步的五根身份仍需检查。限额与分块实现仅用于研究驱动。

2026-12-22。[反式二苯乙烯 SA3-CAS(14,14)](../../tools/gpu/research/casscf/guga/avas14/README.md)采用八例基准的几何、AVAS 选轨和控制参数，比较逐态 GPU 求解与 Davidson 方向复用。初猜含七个占据和七个虚轨道，均由 π 投影选出。每路五次，均用 11 个宏步和 83 个微步。CASSCF 中位数从 102.70 降至 99.68 秒。35 项 GPU 配对终值和 10 份活性积分通过，50 个共同中间步中能隙超限 20 步。缺少独立 CPU 大空间终值。

[关闭轨道外推的单卡对照](../../tools/gpu/research/casscf/guga/trials/README.md)清理后保留 49 次中小空间单卡收敛，595 项 CPU 终值对照及 49 项活性积分均通过。初次统计含五次已停用的对照，共 54 次、639 项终值。RPSB6 SA3-CAS(12,12) 的组合方案使 CASSCF 中位数从 25.35 降至 23.49 秒，早期放宽增加了中间步偏差。生产默认未改。

[GPU 原 CSF 与 GUGA 六例对照](../../tools/gpu/research/casscf/guga/choice/README.md)完成 133 次单卡收敛，覆盖 SA3 至 SA8、CAS(6,6) 至 CAS(12,12)。RPSB6 的隐式 GUGA 将 CASSCF 中位数从 27.17 降至 25.36 秒，CI 期间节省 1.01 GiB，全程峰值仍由 RHF 决定。二苯乙烯 SA5-CAS(10,10) 从 8.73 降至 8.45 秒。终值及活性积分通过，原 GPU 对照的中间能隙超限 25 / 1,660 步。自动选择和两档预算只在研究程序中启用。

[四例独立对照](../../tools/gpu/research/casscf/guga/README.md)覆盖 CAS(8,8)、(10,10)、(12,12)。包含原调度及各对照组的 61 次 GPU 运行，787 项终值和 61 次完整活性积分检查通过。共同未收敛步骤中，态能量无超限，能隙累计 842 次超限，逐组记录单列。反式二苯乙烯保留显式 H 时全程跟踪峰值从 4.61 降至 3.66 GiB。RPSB6 的 CI 期间峰值减少 1.087 GiB，全程峰值仍由 RHF 决定，三次 CASSCF 中位用时从 27.53 降至 26.69 秒。原型只在研究目录启用，未改变生产路径。

[后续单卡对照](../../tools/gpu/research/casscf/guga/OPTIMIZATION.md)在 CAS(12,12) 按图跳过零连接并预计算地址，三根隐式乘法减少约 15% 用时。再拆分实数同态 RDM 后，RPSB6 的 CASSCF 中位用时从本轮原 GPU 的 27.20 降至 25.27 秒，CI 期间峰值少 1.008 GiB，全程峰值不变。完整 Gram 试选 Ozaki II 的整程为 25.45 秒。水、萘和 RPSB6 共 34 次完成的 GPU 运行，328 项终值和 34 项活性积分检查通过。对 CPU 的 662 个共同中间步骤中，能隙有 282 步超限。相同序号的原 GPU 对照无中间步超限。两次早期计时中断经修复后重新跑完。生产默认值未变。

## 轨道外推与算子回归

[新一轮八例对照](../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/README.md)比较同日改前、默认和开启外推的程序。四苯乙烯开启外推后三次均为 82 个宏步和 1,206 个微步。CASSCF 用时中位数 161.72 秒，改前单次 324.62 秒。三次活性积分的完整 Frobenius 误差均为 6.754e−16。改前样本出现积分回退，旧 CPU 参考缺少当前格式的程序记录，计时作为工程对照。

轨道外推由 `casscf_opt.orbital_extrapolation` 显式开启，默认关闭。[技术决策](DECISION.md)与[论文对照](casscf/LITERATURE.md)分别说明数值保护和性能瓶颈。

33 次 GPU 运行对照预先规定的 CPU 参考，36 项 RHF、153 项态能量及 303 项能隙最大绝对误差分别为 6.594e−10、7.567e−10 和 3.610e−10 Eh。各类 `failed` 和 `abs_fallback` 均为零。[完整记录](../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/acceptance/results.json)包含逐步偏差、外推步与相邻态能隙。六例使用历史 CPU 参考，程序记录不全，全组性能审计退出码为 2。萘以 4 线程 CPU 正式验收。历史 8 线程 CPU 仅用于诊断，额外的 2 项 RHF 与 6 项态能量超限。

## 更早的构建回归

同日的 CPU 和 CUDA 构建回归均关闭 SMITH。水分子独立 RHF 的 62 项检查通过，终值差 1.748e−12 Eh。另用 SA5-CAS(8,8) 做 1 次 CPU 和 5 次 GPU 计算。80 项终值与 5 次积分检查全部通过。[重建条件与结果](../../tools/gpu/research/casscf/stable/water-20261221/README.md)记录了具体范围。本次调整终值门限后，八例均复用原始数据。

## 按现行门限复核原始日志

使用[八例输入](../../tools/gpu/research/casscf/stable/inputs/)和原始运行目录 `bench8-CQjGmW/runs`，包含完整的四苯乙烯 CPU 对照。按[现行终值门限](VALIDATION.md) 1e−9 Eh 重读同一批日志，未重跑电子结构计算。下表仅列正式 CPU 参考，能量单位为 Hartree。失败数累计所有复测和正式参考，活性积分按每次 GPU 运行独立统计。

| 体系 | RHF、态、能隙失败数 | 活性积分失败数 | 说明 |
|---|---|---|---|
| 水、富烯、噁唑、反式二苯乙烯 | 各 0 / 0 / 0 | 各 0 | 终值与固定输入检查通过 |
| 环氧乙烷 | 0 / 0 / 0 | 0 | 微步有 1480 和 1483 两种，性能待复核 |
| 四苯乙烯 TPE | 0 / 0 / 0 | 3 | 最大态能量差 6.324e−10，最大能隙差 2.703e−10 |
| 萘 | 0 / 0 / 0 | 0 | 4 线程参考最大态能量差 1.266e−10。8 线程仅用于诊断 |
| 11-顺式 RPSB6 | 0 / 0 / 0 | 0 | 8 线程参考的 RHF 和态能量最大差分别为 6.594e−10、7.245e−10。4 线程通过 |

36 项 RHF 总能量、153 项态能量、303 项能隙均通过，最大绝对误差分别为 6.594e−10、7.245e−10、2.703e−10 Eh。33 次活性积分检查中有 3 次失败。两类检查均无缺测。

本次保存了[逐项差值](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/differences.csv)、[耗时和步数](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/timing.csv)与[完整记录](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/results.json)。旧样本缺少新格式的程序记录，无法据此确认每次使用同一版本。

[早期八例表](../../tools/gpu/research/casscf/stable/README.md)生成时 TPE 尚未完成。随后按 [1e−10 Eh 复核](../../tools/gpu/research/casscf/stable/recheck-20261221/results.json)时有 31 项终值超限。两次复核使用相同的能量值和正式参考，变化来自终值比较门限。

在仓库根目录执行以下命令可以重建结果。输出目录须为空或尚未创建。保留原始运行目录和 CSF 表路径。当前数据因 TPE 积分检查失败返回 1。

```bash
bench=tools/gpu/research/casscf/stable
out=$(mktemp -d "$BAGEL_WORK/scratch/recheck.XXXXXXXX")
python3 -B "$bench/audit.py" "$BAGEL_WORK/bench8-CQjGmW/runs" "$out/report"
```

## 其他覆盖范围

- [DF-RHF](rhf/README.md) 的白化、融合和精度已有独立实验。[精度论文](../../papers/df-rhf-precision/README.md)沿用研究时的 1e−10 Eh 终值比较门限。第五轮复算 77 份收敛记录和 14,093 个非零列，核对原生 FP64 相消尺度、快速缩放的适用条件及固定密度能量响应。第六轮补充修改版 BAGEL 和 GEMMul8 的源码与复算说明，区分从分子输入重跑五组主测和从现有记录重建图表。30 个结果文件和 16 个图件与前版逐字节一致，未重跑电子结构或计时。[修订记录](../../papers/df-rhf-precision/revision-notes.md)列出验证范围和超限对照。
- [CASSCF](casscf/README.md) 的初态、积分和轨道稳定性研究保留 24 次运行，其中 23 次收敛。另有 [23 组对照和 9 组曲率检查](../../tools/gpu/research/casscf/data/README.md)。这些研究改变了物理或数值条件，不能合并到八例统计中。
- [SC-NEVPT2](nevpt2/README.md) 已接入 CPU 分块、四阶图投影、单卡外部收缩和可选 GPU Gram。固定参考态下，七例 15 个根相对原始 CPU 的 45 项总能量、360 个分项和 48 个能隙均通过。包含 RPSB6 的 CAS(12,12) 基态。四苯乙烯另做了基态 CPU 投影与单卡能量对照和完整张量检查。[分项、计时与未覆盖范围](../../tools/gpu/research/nevpt2/README.md)单独记录，默认仍用原始 CPU。
- [CASSCF 与 SC-NEVPT2 的单卡交接](../../tools/gpu/research/nevpt2/FUSION.md)已在八例基态对照旧版单卡。七例各测三次，四苯乙烯一次。微扰耗时的中位数之和从 111.77 降至 10.50 秒，整程从 521.53 降至 419.25 秒。36 项总能量、288 项分量通过。另对照七例独立原始 CPU 微扰，最大总能量差 9.69×10⁻¹¹ Eh。[四苯乙烯补测](../../tools/gpu/research/nevpt2/TPE.md)中，同一 CPU 归档上的基态微扰由 738.02 降至 28.62 秒，总能量差 1.14×10⁻¹³ Eh。独立收敛后融合单卡与原始 CPU 的微扰总能量差为 1.60×10⁻⁹ Eh，相关能、总能量和 `(-1)` 分项均超限。**本次四苯乙烯基态结果例外通过**，自动审计记录和统一门限保持不变。尚缺融合路径的微扰能隙和完整逐步能量诊断。萘的历史 8 线程 CPU 诊断仍从 RHF 超限，4 线程验收通过。
- [XMS-CASPT2 单卡能量](caspt2/README.md)已支持设备 DF 交接、GPU Fock 与跨态 aibj 源项变换。[三次轮换](../../tools/gpu/research/caspt2/DF.md)对照[上一版](../../tools/gpu/research/caspt2/STAGES.md)，同一归档的 PT2 中位秒数为富烯 0.72 → 0.53、环氧乙烷 1.70 → 1.42、噁唑 4.95 → 4.76、反式二苯乙烯 10.47 → 8.34。连续运行的反式二苯乙烯 PT2 为 10.23 → 7.92 秒，整程 21.56 → 18.52 秒。Ozaki II 缩短 K2ext，整段收益未确认，默认关闭。四例归档与 CPU 的 19 个态、44 个能隙及 6,872 项算子对照均通过，11 项子空间对照使用绝对门限。独立 CPU 与 GPU 只从 RHF 起算了富烯和噁唑。噁唑仍有 9 个未收敛宏步的能隙诊断超限，终值通过。梯度和非绝热耦合仍用 CPU。[RDM 模块拆分后复测](../../tools/gpu/research/caspt2/README.md#模块拆分后的回归)中，四例归档的 CPU 和 GPU 态能量各自与拆分前逐项相同。
- [CASSCF 分母复测](../../tools/gpu/research/caspt2/results/ref-2/results.json)中，三例改前、改后各五次，GPU 的共同宏步和收敛能量一致。环氧乙烷的分母中位时间从 0.581 降至 0.563 秒，CASSCF 从 6.92 降至 6.90 秒。富烯、噁唑的 CASSCF 中位数持平。独立 CPU 与 GPU 在环氧乙烷上的迭代轨迹仍有差异，终值通过。这组复测单独统计。
