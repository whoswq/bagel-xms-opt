# 单卡基准输入与参数

[清单](suite.json)指定常规集合、可用后端和各方法追加的任务。每个体系的 `input.json` 保存完整几何、HF、AVAS 和 CASSCF 条件。[开发说明](../../docs/gpu/DEVELOPMENT.md)介绍构建、制表、运行和数值比较。[测量表](../../docs/gpu/BENCHMARK.md)单列实际使用的构建和线程数。

## 闭壳层基态 CCSD(T)

[独立输入清单](ccsdt/suite.json)的默认八例依次为 CO₂、乙烯、水、乙醇、环丙烷、丙烷、丙酮和丙二醛。水沿用 [watertz](watertz/input.json) 的分子与 HF 块，使用 cc-pVTZ。其余七例使用 cc-pVDZ。辅助基均为相应的 JKFIT。清单注明理想化几何和 G2 数据来源，丙二醛取二醛式。其余小分子仅供诊断。

`nitrobenzene` 是独立的纯 CCSD 扩展算例，使用 cc-pVDZ 和 cc-pVDZ-JKFIT。中性硝基苯 C₆H₅NO₂ 为未经优化的平面模型。苯环为正六边形，C–C 1.395 Å，C–H 1.085 Å，C–N 1.470 Å，N–O 1.225 Å，O–N–O 124°。全电子空间包含 32 个双占轨道、119 个虚轨道和 745 个辅助函数。用 [`--ccsd-only --cases nitrobenzene`](../../docs/gpu/DEVELOPMENT.md#基态-ccsdt) 单独运行。

扩大规模时显式选择 [富烯](fulvene/input.json)（cc-pVDZ）、[噁唑](ox/input.json)（aug-cc-pVDZ）和[环氧乙烷](oxirane/input.json)（aug-cc-pVTZ）。直接取原分子和 HF 块，移除分子块的 GPU 配置，统一从 CPU RHF 开始。

全部为中性闭壳层、球谐 AO、全电子。RHF 阈值 1e−11、最多 100 步。CCSD 能量变化和振幅更新二范数阈值分别为 1e−10 和 1e−8，最多 60 步，DIIS 深度 7。[生成输入与后端核验](../../docs/gpu/DEVELOPMENT.md#基态-ccsdt)使用专用入口，不改变下文多参考标准集。

## 闭壳层基态 CC3

使用[同一份基态 CC 清单](ccsdt/suite.json)和上面的常规八例。`python3 -m tools.ccbench --cc3` 把方法名设为 `cc3`，保留几何、主基、辅助基、全电子空间、CPU RHF、DIIS 和收敛参数。默认四个后端与 CCSD(T) 一致。[小体系配对复现](../../docs/gpu/DEVELOPMENT.md#基态-cc3)同时给出三激发反馈、求解器和整程时间。此方法只支持稠密存储。

## EOM-CC3

[单重态 EOM-CC3](../../docs/gpu/cc/EOM_CC3.md) 在下述 EOM-CCSD 的 `plan`、`prepare`、`compare` 命令中增加 `--cc3`，方法块为 `eom-cc3`。保持同一份分子、RHF、冻核、根数和迭代参数，基态改为迭代 CC3。默认两端均为 FP64，单卡搜索对照另用 `--gpu-precision fast`。[复现示例](../../docs/gpu/DEVELOPMENT.md#eom-cc3)采用水的单根和四根输入。只支持稠密存储。

## EOM-CCSD

[单重态 EOM 基准](../../tools/gpu/bench/eom.py)读取下表常规八例的分子与 HF 块。去掉分子块的设备配置，使两端从相同 CPU RHF 开始。按 [suite.json](suite.json) 的 `frozen` 列冻结内层，默认求 `nstate - 1` 个单重激发态。用 `--single` 指定 `nroots=1` 时，只求最低单重激发态，并可与多根结果的第一根核对。计算使用全部其余占据轨道和全部虚轨道，不需要 AVAS、活性空间或 CSF 表。两种方法的同序号根不保证具有相同的态性质。

基态迭代参数取 [CC 清单](ccsdt/suite.json) 的 `cc` 段。两端均用 FP64，EOM 残差阈值为 1e−8 Eh，最多 80 轮，子空间上限 32 列。[运行前预检](../../docs/gpu/DEVELOPMENT.md#eom-ccsd)列出稠密块维数。输入可生成不代表当前实现或设备能容纳该任务。

## DF-RI-ADC(2)

[ADC 入口](../../tools/gpu/bench/adc.py)保留常规八例的几何、主基、辅助基、HF 输入和清单中的 `frozen`。采用全虚空间并关联其余占据轨道。基态为 MP2，单重激发根数同 EOM，默认 `nstate - 1`，`--single` 只求第一根。ADC 完整残差阈值为 1e−8 Eh，最多 80 轮，子空间上限 32 列。CPU 走 DF-RHF 与 ADC 双精度，单卡从几何开始使用驻留 RHF。基准精度选项为 `fp64` 和 `fast`，两者均用双精度重算终态残差。[复现和比较](../../docs/gpu/DEVELOPMENT.md#df-ri-adc2)单列独立自旋轨道矩阵核验。

## 体系

常规集合为以下前八项。最后两项仅在明确点名单例时单独运行，均可经同一 GPU 程序请求 CASSCF 或 XMS-CASPT2 能量。`dz14` 另支持[完整 XMS 联合任务的容量验证](../../docs/gpu/DEVELOPMENT.md#最小任务和标准集)。均为闭壳层 RHF 和等权单重态平均，`nspin=0`。SA𝑛 中每个态的权重为 1/𝑛。辅助基组一律为同名轨道基组加 `-jkfit`。AO 采用球谐函数。下表双占数为 CASSCF 非活性轨道数，冻核数为后续冻结原子内层时从双占空间中扣除的轨道数。单独 CASSCF 不扣除该列。

| 体系 | 原子 | 电子 | 电荷 | 基组 | AO / 辅助函数 | 双占 / 冻核 | 态数与 CAS | 单重态 CSF |
|---|---:|---:|---:|---|---:|---:|---|---:|
| [水](watertz/input.json) | 3 | 10 | 0 | cc-pVTZ | 58 / 139 | 1 / 1 | SA5 (8,8) | 1,764 |
| [富烯](fulvene/input.json) | 12 | 42 | 0 | cc-pVDZ | 114 / 558 | 18 / 6 | SA3 (6,6) | 175 |
| [噁唑](ox/input.json) | 8 | 36 | 0 | aug-cc-pVDZ | 142 / 526 | 12 / 5 | SA8 (12,10) | 13,860 |
| [环氧乙烷](oxirane/input.json) | 7 | 24 | 0 | aug-cc-pVTZ | 230 / 496 | 9 / 3 | SA3 (6,8) | 1,176 |
| [反式二苯乙烯](dz/input.json) | 26 | 96 | 0 | cc-pVDZ | 256 / 1,256 | 43 / 14 | SA5 (10,10) | 19,404 |
| [四苯乙烯](tpe/input.json) | 46 | 176 | 0 | aug-cc-pVDZ | 778 / 2,876 | 83 / 26 | SA3 (10,10) | 19,404 |
| [萘](naphthalene/input.json) | 18 | 68 | 0 | aug-cc-pVTZ | 644 / 1,408 | 29 / 10 | SA3 (10,10) | 19,404 |
| [11-顺式 RPSB6](rpsb6/input.json) | 54 | 164 | +1 | cc-pVDZ | 468 / 2,276 | 76 / 22 | SA3 (12,12) | 226,512 |
| [反式二苯乙烯，大活性空间](dz14/input.json) | 26 | 96 | 0 | cc-pVDZ | 256 / 1,256 | 41 / 14 | SA3 (14,14) | 2,760,615 |
| [未取代 DPP 平行二聚体](dpp16/input.json) | 28 | 140 | 0 | cc-pVDZ | 320 / 1,584 | 62 / 20 | SA5 (16,16) | 34,763,300 |

### watertz

[水](watertz/input.json)沿用[水分子选轨示例](../../examples/active_guess/water.json)的 bohr 坐标。指定面外 p 孤对、面内 sp² 孤对和两条 O–H 键。

### fulvene

[富烯](fulvene/input.json)采用[示例 01](../../examples/xms_opt/01_single_point_efn_det.json)的 Å 坐标。五元环和环外碳分别定义局部 π 平面。

### ox

[噁唑](ox/input.json)采用[示例 02](../../examples/xms_opt/02_large_cas_efn_native_csf.json)的 Å 坐标。目标为五元环 π 和 O、N 的面内 sp² 孤对。

### oxirane

[环氧乙烷](oxirane/input.json)采用 ASE G2 的 CH2OCH2 构型，单位为 Å。指定氧的面外 p 孤对与两条 C–O 键。每条键提供一对 σ 和 σ* 方向，另从正交余空间补入三条最低能虚轨道。当前 SA3 (6,8) 使用 `cas6-8.bgcsf`。复现历史 SA3 (6,7) 时将 `active_guess.nact` 设为 7，使用 `cas6-7.bgcsf` 和 490 个单重态 CSF。两组结果分开比较。

### dz

[反式二苯乙烯](dz/input.json)采用[几何生成器](../../tools/gpu/research/casscf/full_inputs.py)中 `stilbene()` 的 Å 坐标。中心双键与两个扭转苯环各有一个局部 π 平面。

### tpe

[四苯乙烯](tpe/input.json)取[模型生成器](../../tools/gpu/inputs.py)中 `make(1)` 的单体，单位为 Å。分别指定中心双键与四个苯环的局部 π 平面。

### naphthalene

[萘](naphthalene/input.json)采用 Psi4 数据库 BAKERJCC93 的平面构型，单位为 bohr。十个碳原子均以面外 p 轨道为目标。

### rpsb6

[11-顺式 RPSB6](rpsb6/input.json)取 AmberTools 25 的 `grad_rpsb_meoh_rhf_321g.in` 中前 54 个量子区原子，保留原顺序和 Å 坐标，去除外部点电荷。目标为十二个 π 中心，以相邻原子定义各中心的局部平面。

### dz14

[三态反式二苯乙烯](dz14/input.json)沿用 [dz](#dz) 的 Å 坐标与 π 目标。使用常规 CUDA 版 `BAGEL` 和约 12.8 GiB 的 CSF 表。程序[根据可用显存选择 CI 工作区](../../docs/gpu/casscf/CI.md#显存预算与逐态工作区)。仅在明确点名时单独运行。可测 GPU CASSCF 或 XMS-CASPT2 能量，或按[容量验证流程](../../docs/gpu/DEVELOPMENT.md)合算 GPU XMS-CASPT2 能量、梯度和导数耦合。无 CPU 计时。

### dpp16

[平行 DPP 二聚体](dpp16/input.json)的[模型](../../tools/gpu/research/casscf/guga/dpp16/dpp.xyz)由 DF-RHF/cc-pVDZ 优化的单体恢复平面及反演对称、沿法向平移而成，间距 4.5 Å。未优化二聚体几何。目标为 C、O 面外 p 轨道。标准能量任务采用普通 CUDA 版 `BAGEL`，使用 `fast` 和 DF 复用。CASSCF 与 SMITH 在同一进程执行。保留 `cas16-16.bgcsf` 表名，没有该表时程序按维数预检。常规图超出容量后才尝试[压缩 GUGA](../../docs/gpu/casscf/CI.md#压缩-guga-与容量拒绝)，仍放不下就停止。无需预生成 16 轨道全表。仅限单独点名的 GPU 能量任务，无 CPU 计时。旧[独立驱动](../../tools/gpu/research/casscf/guga/dpp16/full.sh)保留作历史复现。

## 独立开壳层样例

[中性 Li₃](li3/rohf.json) 使用非等边三角形测试构型，坐标单位为 Å，未优化几何。9 个电子，`charge=0`、`nopen=1`，α、β 占据数分别为 5、4。默认 ROHF，可用[独立对照脚本](../../docs/gpu/DEVELOPMENT.md#li3-开壳层单点)选择 UHF。两者均使用 `thresh=1e-11`、`maxiter=100`，默认 `fast`。另外两档为 `accurate` 和 `fp64`，均沿用 RHF 的[驻留迭代和精度切换规则](../../docs/gpu/rhf/FLOW.md)。该样例独立于常规八例。

轨道基为 [aug-cc-pVTZ](../../src/basis/aug-cc-pvtz.json)，共 138 个球谐 AO。仓库的 [aug-cc-pVTZ-JKFIT](../../src/basis/aug-cc-pvtz-jkfit.json) 无 Li 条目，因此显式选用 [TZVPP-JKFIT](../../src/basis/tzvpp-jkfit.json) 的 153 个辅助函数拟合 J 和 K。CPU 与 GPU 使用相同的拟合基，能量对照只检验实现一致性，无法估计密度拟合相对四中心积分的误差。

## Li3 双重态标准基准

[li3_sa2](li3_sa2/input.json) 沿用上述几何、基组和 ROHF 条件。用三个 Li 的 2s 作 AVAS 目标，保留单占轨道。两条投影轨道、一条单占轨道和九条前线补足轨道组成等权 SA2-CAS(3,12)。活性空间内有 2 个 α 和 1 个 β 电子，792 个行列式、572 个双重态 CSF。XMS 冻结全部三个双占轨道，相关双占数为零，虚轨道数为 123。

[基准工具](../../docs/gpu/DEVELOPMENT.md#li3-双重态基准)显式选择 `--cases li3_sa2`。七项任务以 ROHF 单点开始，CASSCF 和 XMS-CASPT2 各测能量、能量与 D₁ 梯度、再加 D₀ 到 D₁ 完整导数耦合。独立的 [SA3-CAS(3,3) 输入](li3/input.json) 仅用于小空间回归。

## 双重态自由基

两例均为中性双重态，使用未优化的测试构型、ROHF、球谐 aug-cc-pVTZ 和 aug-cc-pVTZ-JKFIT。AVAS 投影到各碳原子的局部面外 2p 轨道，保留单占轨道。各态等权，XMS 冻结所有碳 1s。两例都需显式指定，见[制表与复现](../../docs/gpu/DEVELOPMENT.md#双重态自由基)和[已确认结果](../../docs/gpu/BENCHMARK.md#双重态自由基的-xms-caspt2)。

| 输入 | α / β | AO / 辅助 | 双占 / 冻核 | 活性空间 | CSF | XMS 任务 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| [环戊二烯基自由基 cp](cp/input.json) | 18 / 17 | 345 / 750 | 15 / 5 | SA2 (5,5) | 75 | 两态能量、D₁ 梯度、D₀–D₁ 完整耦合 |
| [三苯甲基自由基 trityl](trityl/input.json) | 65 / 64 | 1219 / 2666 | 59 / 19 | SA3 (11,11) | 104,544 | 三态能量 |

`cp` 为轻微畸变的平面五元环。`trityl` 为桨形构型，三个苯环相对中心平面分别扭转 32°、36°、39°。**三苯甲基通常不做基准测试**，仅在明确点名且容量足够时单独运行，排查运行库时优先用[独立 Gram 检查](../../docs/gpu/DEVELOPMENT.md#检查批量整数乘法和-gram)。

## 求解参数

| 项目 | 输入设置 |
|---|---|
| RHF | `thresh=1e-11`，`maxiter=100`，`report_scf=true` |
| AO 重叠 | 水和萘显式给出 `molecule.thresh_overlap=1e-10`，其余沿用程序缺省值 |
| AVAS | `threshold=0.2`，定向孤对和键优先保留，π 投影筛选后按前线轨道补足或截取。实际轨道见各作业的 `guess.json` |
| CASSCF | `thresh=1e-10`，`maxiter=200`，原生 CSF，末步半正则化 |
| CI | `thresh_fci=1e-10`，`maxiter_fci=100`。保留求解器对有效门限的调整 |
| 微迭代 | `thresh_micro=1e-10`，`thresh_microstep=1e-4`，`maxiter_micro=100` |
| XMS-CASPT2 | SS-SR，冻核，虚移 0.2 Eh，`thresh=1e-10`，`maxiter=200`，`maxtile=24` |
| CASSCF 或 XMS 导数 | `zthresh=1e-10`，每项 `maxziter=400`。梯度取第 1 态，完整导数耦合取第 0、1 态，支持单独或联合请求 |
| SC-NEVPT2 | 沿用基态连续计算 `istate=0`，使用同一套态平均 CASSCF 参考。多根微扰和导数未纳入 |
| MRCI | 能量任务输出 +Q 和 +Qrot。冻结核、求解门限和最大迭代数沿用 SMITH 缺省值。MRCI 求解器仍在 CPU 执行 |

## 构建与运行环境

[七条计算流程](../../docs/gpu/IMPLEMENTATIONS.md#七条计算流程)给出方法、任务参数和输出文件。[三档回归](../../docs/gpu/DEVELOPMENT.md#七条流程的回归)按所选常规体系生成或运行整组任务。

- `prepare` 无须可执行文件。未指定 `--tables` 时保留表名。运行时读取 `--tables` 或 `.local/benchmarks/tables` 下的 BGCSF01 表，检查电子数与轨道数后写入完整路径。
- CPU 输入移除分子 GPU 块，闭壳层 RHF 另启用 `compensated_df`。单卡模板指定设备 0、显存比例 0.95、驻留 SCF 和 DF 复用。`--no-reuse-df` 关闭相邻阶段的 DF 交接。
- 常规 GPU 作业使用[三档精度](../../docs/gpu/common/PRECISION.md)。`--precision fast` 为默认，20 模准备、14 模迭代、18 模末期校正。`--precision accurate` 同样用 20 模准备，直接以 18 模迭代。`--precision fp64` 请求原生双精度。算术选项不改变模板和收敛阈值，实际执行与回退以日志为准。
- [单卡精度对照](../../docs/gpu/DEVELOPMENT.md#单卡精度对照)使用 `report --runs "$out/fast" --gpu-reference "$out/accurate"`。参照目录须为同方法、同任务的单次 `accurate` 运行目录。
- 默认 CPU 与 GPU 主机均使用四线程、各一次独立进程。用 `--threads`、`--device` 和 `--repeat` 指定资源及样本数。进程继承启动者的 CPU 亲和性，OpenMP 按核紧密绑定，MKL 与 OpenMP 同线程数，OpenBLAS 单线程。计时排除锁等待，重复样本报告中位数，单样本单列。
- 运行目录中 `environment/system.json` 记录 CPU 型号、核数、亲和性、内存限制、GPU 型号和显存、构建选项、程序版本与工作区改动。每次的 `metadata.json` 和 `run.log` 分别记录启动参数、线程设置及实际执行信息。CUDA、编译器、MPI、MKL、GEMMul8 等版本依据构建和运行环境记录，无法取得的值留空。
