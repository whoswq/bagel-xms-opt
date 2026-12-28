# 正交振幅和伴随求解

[CASPT2::solve_linear_orthogonal](../../../src/smith/caspt2/CASPT2.cc) 处理旋转后各参考态的源项、外部激发及分母。[正交化](../../../src/smith/orthogonal.cc)在重叠度量的保留空间中构造 $X^\mathsf{T}SX=I$。对维数 $k$ 的稠密度量，分解为 $O(k^3)$，存储为 $O(k^2)$。保留秩、位移和分母保护由输入和求解器决定。

## 参考态与内收缩

设 $|\widetilde I\rangle$ 为态平均 Fock 矩阵旋转后的参考态，$\hat E_\Omega$ 为激发算符。两种内收缩都可组装并对角化多态有效哈密顿量。它们为目标根 $K$ 选择的一阶波函数空间不同。

| 输入 | 一阶波函数 | 求解范围 |
| --- | --- | --- |
| SS-SR，`sssr=true` | $\sum_\Omega t_{\Omega K}\hat E_\Omega\lvert\widetilde K\rangle$ | 只从当前参考态生成激发。支持设备常驻和外部双激发消元 |
| MS-MR，`sssr=false` | $\sum_{I,\Omega}t_{\Omega I,K}\hat E_\Omega\lvert\widetilde I\rangle$ | 每根都在相同的联合空间求解。保留跨参考态的重叠、分母和残差 |

在简并 Fock 子空间内，正交旋转可以改变 SS-SR 的单根激发空间。若要区分物理分裂和内收缩的影响，应固定轨道与 CI 子空间，在简并组内旋转参考向量，把有效矩阵变回同一坐标系，再比较能谱和不同不可约表示间的禁阻矩阵元。只检查求解残差或矩阵的厄米性无法发现这类误差。参见[原始 XMS 公式](https://doi.org/10.1063/1.3633329)、[SS-SR 不变性的限制](https://escholarship.org/content/qt00r5d2br/qt00r5d2br.pdf#page=7)及[虚移与对角能量校正](https://arxiv.org/pdf/1904.06718#page=3)。

[SMITH 启动信息](../../../src/smith/smith.cc)只估算部分张量容量。MS-MR 每个目标根有多份参考态分块，正交基还须计入实际分配的分母、RDM 和求解子空间。启动估算不能作为峰值内存上限。

## 算子和求解

1. 记含移位的正交算子为 $A$，源项为 $s$，振幅满足 $At=-s$。按目标构造的伴随右端 $g$ 满足 $A^\mathsf{T}\lambda=-g$。主机[残差](../../../src/smith/caspt2/orthogonal_residual.h)及[设备残差](../../../src/smith/caspt2/cuda/residual.cu)都保留各激发扇区的排列和自旋组合。
2. A1 Schur 路径消去外部双激发块 $D$，迭代作用为 $A_{11}-A_{12}D^{-1}A_{21}$，最后回代。只有在对角标记仅影响 aibj、投影和位移等条件均相容时才共享外部源项。导数任务还要求混合伴随右端独立构造，能够直接取用已缓存的投影残差。设备分母的适用条件见[分母实现](../../../src/smith/caspt2/cuda/denominator.cu)和调用处。
3. 长度 $M$、宽度 $m$ 的振幅与像占 $O(Mm)$，新增投影列为 $O(Mm)$。仅设备[子空间](../../../src/smith/caspt2/cuda/subspace.cu)可用时，主机生成作用，设备保存列并返回方向。满足本地存储、融合更新、分母布局及 Schur 条件时，[常驻求解](../../../src/smith/caspt2/resident_solver.h)在设备生成残差、归一化、投影、更新和重启。主机解小矩阵，回传权重。
4. [预计算 λ](../../../src/smith/caspt2/CASPT2.cc)可对同一算子的兼容目标批量求解。不同右端独立判断收敛。缩小并发和子空间仍不可行时，使用保存的原始右端顺序求解。保留原始生成队列处理非正交或其他不兼容条件。

[主机向量运算](../../../src/smith/caspt2/solver_vectors.h)供 T、顺序 λ 和批量 λ 共用，按固定的面板次序归约点积和范数。[冗余基 Schur 实现](../../../src/smith/caspt2/host_schur.h)独立计算外部双激发的消元和回代，供非 A1 求解和显式算子核验使用。三种求解流程的调度、收敛记录和回退仍由 [CASPT2.cc](../../../src/smith/caspt2/CASPT2.cc) 负责。

## MS-MR 逐根求能

实数单进程 XMS 单点使用正交基、内部密度矩阵、`solver_mem_opt` 和 `share_solver_denom` 时，[求解器](../../../src/smith/caspt2/CASPT2.cc)保留全部参考态，只为当前目标根分配正交源项、振幅、残差和一份只读分母。设目标根数和参考态数均为 $n$，一个联合向量含 $M$ 个实数，这四项的存储由 $6nM$ 降为 $4M$。冗余源项仍按所有有序态对保存。子空间向量、稠密分母矩阵、积分、RDM 和临时工作区另计。改变目标的求解顺序不改变每个目标的参考态数。

1. [跃迁密度](../../../src/smith/spinfreebase.cc)按 bra 共享自旋无关激发列。MS-MR 要求所有跨态的 Fock 收缩四阶密度。利用实数转置补齐反向块，并按两个方向填入共同度量和零阶哈密顿量。
2. [分母](../../../src/smith/denom.cc)在所有参考态组成的联合空间中求解，按列块保存变换 $Y$ 和可选的 $Z=YS$。非零虚移下，[联合残差](../../../src/smith/caspt2/msmr_residual.h)以 $Y_I$、$Z_I$ 的收缩构造扇区间的耦合。纯外部双激发仍有 $n$ 份，不能把不同参考态的分母合并。闭壳或虚轨道 Fock 块未通过对角性检查、布局不相容或 `orth_residual=off` 时使用逐态对作用。
3. 默认在回代后用原始方程重建完整残差，包含全部 $n^2$ 个有序参考态对。设备用联合矩阵收缩，主机用生成队列逐对收缩。若未达到原阈值，在余下迭代次数内求精。`orth_residual=check` 另对首个归一化方向比较两种作用。
4. 设 $x$ 为求解器向量，$D$ 为虚移方程的有符号分母，物理振幅为 $T=Dx$，$M_s$ 为自旋度量。参考权重用 $1/(1+T^\mathsf{T}M_sT)$，从带虚移的泛函中扣除 $\eta^2 T^\mathsf{T}M_s x$。启用 `projected_residual`、`orthogonal_norm=auto` 且要求收敛时，逐根计算这两项和有效哈密顿量的整行，再释放当前根振幅。所有行完成后才作厄米平均和对角化。

逐根释放不用于 NAMD、解析导数和外部 RDM。`MSMR_TARGET_STORAGE` 表示逐根分配，`MSMR_ORTHOGONAL_ACTION` 表示是否启用联合残差。数值比较须读取各根 `CASPT2_STATE` 及最终的 `CASPT2_ENERGY_FULLPREC`，启用 `caspt2_iter_profile` 才有这两项完整输出。

### MS-MR 的单卡路径

未冻结的双占轨道数为正时，[正交变换](../../../src/smith/caspt2/cuda/msmr_transform.cuh)在设备保存七类联合块，依次处理各参考态的冗余向量。前向累加各列块的投影，回变换使用同一列块的转置和实际分母。若双占轨道全部冻结，[布局](../../../src/smith/caspt2/resident_layout.h)在主机打包仅存的 ARBS 与 ARST，设备跳过含双占指标的扇区。空块的占位标量不参与迭代。

非零虚移的实数 XMS 单点在启用设备子空间、设备残差、Schur 消元和原方程核验时，可使用 [FP64 常驻求解](../../../src/smith/caspt2/cuda/msmr.cuh)。显式核对模式、每轮打印能量、梯度和 NAMD 不走此路径。设 $R$ 为所有含活性指标的扇区，$E$ 为所有参考态的纯外部双激发。第 $I$ 个参考态的外部对角块为 $B_I=(\Delta_{IK}^{abij})^2+\eta^2$。程序按参考态分别消元和回代，用同一个工作区依次计算各块的贡献。

$$ S=A_{RR}-A_{RE}B^{-1}A_{ER},\quad b=s_R-A_{RE}B^{-1}s_E,\quad x_E=-B^{-1}(s_E+A_{ER}x_R). $$

在 $R$ 中取 $P=\operatorname{diag}(D_R^2+\eta^2)^{-1}$、$x_R=Pz$。每步形成 $w=SP r$，以 $\alpha=(r^\mathsf{T}w)/(w^\mathsf{T}w)$ 更新 $z\leftarrow z-\alpha r$ 和 $r\leftarrow r-\alpha w$。这一步沿右预条件方向最小化残差。求解器在算子工作区之外仅保留 $z,r$ 两列，每轮只向主机返回归约标量。回代时重读原始外部源项。没有外部双激发时，约化方程直接使用 $A_{RR}$ 和 $s_R$。

短递推达到投影阈值、停滞或用完步数后，设备重新计算原方程。对含活性指标的扇区 $p$，记 $S_p$、$W_p$ 为[分母构造](../../../src/smith/denom.cc)时的原始重叠和活性 Fock 矩阵，$\omega_p$ 为外部轨道能组合减目标态零阶能量。对角块的作用是

$$ Y_p\bigl[(W_p+\omega_p S_p)(Y_p^\mathsf{T}D_p x_p)\bigr]+\eta^2 x_p. $$

矩阵的行、列同时覆盖所有参考态，$W_p$ 和 $S_p$ 包含不同参考态间的块。直接应用这两个矩阵可保留接近截断阈值时 $Y_p S_p Y_p^\mathsf{T}$ 与单位阵的偏差。ARBI 和 AIRJ 的交换度量与逆度量在对角块中抵消。扇区间的 13 类耦合沿用 $Y_I,Z_I$ 因子，由物理振幅重新计算。程序还逐个计算 $B_I x_{E,I}+A_{ER,I}x_R+s_{E,I}$，合并所有扇区的范数，在设备上归约含残差的 Hylleraas 能量。

首次完整残差低于原阈值即结束。否则在剩余步数内按 $z\leftarrow z-R_R$ 作对角预条件求精，每次重新回代并计算完整残差。主存需额外保存 $S_p,W_p$，显存需容纳这两项及联合 $Y_p$。三者共需 $24\sum_p d_p^2$ 字节，$d_p$ 为该扇区的联合活性维数。验收复用短递推的残差列，若单个外部块更大，该列扩至能容纳一块。

两条原方程路径以同一源项和同一范数尺度验收。设备路径重新计算联合算子的全部扇区，日常计算通过后即采用设备结果。额外矩阵放不下、设备结果停滞或超限时，[主机路径](../../../src/smith/caspt2/CASPT2.cc)依次对每个参考态对执行[生成队列](../../../src/smith/caspt2/CASPT2_residualq.cc)和[纯外部对角项](../../../src/smith/diagonal.cc)，再投影、加虚移和源项，必要时在剩余步数内用原算子求精。不同 bra 可并行，单个 bra 内保持 ket 的累加顺序。设备运算失败或出现非有限值时从未修改的源项恢复。

实现核对和正式计时分开。两态 LiH 的单步和收敛解、五态水的收敛解都曾将同一组振幅代入设备联合算子和主机生成队列，分别比较完整残差范数与 Hylleraas 能量。五个标准算例的计时使用设备联合算子。主机逐态对复算仅用于开发对照及资源或数值回退。近线性相关时，收缩与求和顺序会影响残差末位。

| 日志 | 含义 |
| --- | --- |
| `MSMR_GPU stage=project`、`expand` | 正交投影和振幅回变换的选路 |
| `MSMR_GPU stage=action` | 联合算子及其常驻工作区 |
| `MSMR_GPU stage=solve` | 常驻迭代和设备求精的总步数、工作向量字节数及求解边界的向量传输量。传输量不含因子上传、独立变换和归约标量 |
| `MSMR_ORDERED_PAIRS` | 开启剖析且使用并行 bra 时，原方程的工作组数与耗时 |
| `MSMR_RESIDUAL_VERIFY`、`CASPT2_STATE` | 核验后端和最终结果。设备核验的 `seconds` 已包含在 `stage=solve` 中，`first`、`all_pairs` 分别为设备求精前后的原方程残差。`gpu_steps` 含设备求精，`iters` 还包括主机求精 |

## MS-MR 的外部双激发分母

以 $K$ 为待求根，$I$ 为激发算符作用的参考态。外部双激发 $ij\to ab$ 保留活性空间的电子构型，因此 $H_0-E_K^{(0)}$ 在这一扇区的对角分母为

$$ \Delta_{IK}^{abij} = \epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j+E_I^{(0)}-E_K^{(0)}. $$

SS-SR 只保留 $I=K$，末两项抵消。MS-MR 为每个 $I$ 保存独立的 aibj 块。使用虚移 $\eta$ 时，[正交基](../../../src/smith/orthogonal.cc)将缩放振幅乘以 $\Delta$ 恢复物理振幅，[残差](../../../src/smith/orthogonal_shift.cc)另加 $\eta^2$ 乘缩放振幅。因此分母的符号也会影响虚移下的振幅方程。

[主机检查](../../../tools/gpu/check_msmr.cc)使用[两态 LiH 输入](../../../tools/gpu/research/caspt2/response/examples/lih-xms-chain.json)，将 aibj 的一个分块置为全 1，比较分母、回变换振幅与[冗余基作用](../../../src/smith/diagonal.cc)除以自旋度量 4 的结果。串行和并行分支分别检查 SS-SR 与 MS-MR，最大误差须小于 $10^{-11}$ Eh。另外检查逐根分配和释放、七类联合块及各参考态纯外部双激发的作用。含 CUDA 的构建可用同一工具的 `--gpu` 选项逐项比较主机与设备的源项投影、残差、振幅回变换。`MSMR_SOLVE_CHECK` 分别在单步和收敛后用原始有序态对方程检查常驻 Schur 求解、回代、完整残差及 Hylleraas 能量。完整能量仍需单独求解。

在源码根目录使用已启用 SMITH 的 CPU 共享库构建，沿用[构建环境](../DEVELOPMENT.md#构建)和同一套编译、链接参数。以下命令用 Bash 在独立目录执行检查。

```bash
root=$PWD
build=$(cd "$(dirname "${BAGEL_CPU_BINARY:?}")/.." && pwd)
mkdir -p .local/experiments
work=$(mktemp -d .local/experiments/msmr.XXXXXXXX)
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$build/src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DHAVE_CONFIG_H -I"$build" -I. \
  tools/gpu/check_msmr.cc -o "$work/check_msmr" "${LDFLAGS[@]}" \
  -L"$build/src/.libs" -Wl,-rpath,"$build/src/.libs" -lbagel "${LIBS[@]}"
(cd "$work" && BAGEL_SHARE="$root/src/basis" ./check_msmr "$root/tools/gpu/research/caspt2/response/examples/lih-xms-chain.json")
```

对含 CUDA 的 SMITH 共享库，将上面的 `BAGEL_CPU_BINARY` 换成 `BAGEL_GPU_BINARY`，使用对应构建的变量。编译增加 `-DBAGEL_CUDA`。将最后一行替换为下面的单卡核验。

```bash
(
  cd "$work" || exit 1
  export BAGEL_SHARE="$root/src/basis"
  flock "$BAGEL_WORK/.gpu0.lock" ./check_msmr --gpu "$root/tools/gpu/research/caspt2/response/examples/lih-xms-chain.json"
)
```

## 全部双占轨道冻结时的振幅

若相关双占数为零，含该类指标的六个扇区都为空。主机保留原来的占位布局。设备只存 ARBS 和 ARST 的保留分量，行数为 $r_{xx}v^2+r_{xxh}v$，其中 $v$ 是虚轨道数。省去 aibj 消元及回代，复用[第六组收缩](../../../src/smith/caspt2/cuda/triples.cuh)的双向耦合，两种置换共用一次矩阵乘法。临时区上界为 $5a^3v$ 个双精度数，其中 $a$ 是活性轨道数。基、因子和残差另计。

单进程正交 SS-SR XMS 的能量和导数沿用融合更新、分母及 Fock 对角性检查。两扇区常驻入口要求至少 $2^{15}$ 个保留分量，常规 Schur 路径仍为 $2^{20}$。显存预算按并发态数分配。两扇区的梯度和耦合共用 T，按目标依次构造 λ，各态仍可并发。对两扇区 T 和直接使用设备边界的 λ，复用同一重叠度量条件数上限 $10^8$。两扇区若超过上限，按态记录 `reason=overlap_condition`，直接走主机 V2。布局不兼容、显存不足、非有限值或核验失败都保留原始右端，交给原求解器。仅当 `CASPT2_GPU_RESIDUAL` 记录 `sectors=2 reason=none` 且 `CASPT2_STATE` 或 `CASPT2_LAMBDA_STATE` 的全部步数均在设备上完成，才计入两扇区常驻求解。

显式 `smith_opt.gpu_verify` 逐步核对投影、更新与布局。两扇区另用主机完整 V2 算子对每步实际振幅重算作用，按各扇区 $10^{-12}$ 的绝对或相对阈值核对累计像。λ 热启动时先恢复初值加修正的完整振幅和原始右端，再核对作用。最终 `v2_iterate_residual` 必须满足原始收敛阈值。[独立标量检查](../../../tools/gpu/research/caspt2/check_residual.cc)另外覆盖非对称因子、两种置换及容量拒绝。

## 独立能量的 T 显存预算

独立 XMS 任务没有 Z 工作区。对适合常驻的较大 A1 Schur 残差，[子空间](../../../src/smith/caspt2/cuda/subspace.cu)读取本卡实时空闲量，按[同一个单态用量模型](../../../src/smith/caspt2/solver_budget.h)限制并发。独占设备时，基和残差先后使用可用量的八成，总额度受两次分配的合计限制。初次分配放不下时，沿用响应求解的子空间重试与临时借用空闲列，保留原始右端用于回退。显式设备上限、指定线程组、核验模式与非绝热动力学会话保留原调度。

只有生成队列对同一 Fock 矩阵的最大值与 Frobenius 范数检查均已通过时，才复用已测的非对角上界。对角元仍需与轨道谱一致。记录 `CASPT2_V2_DIAG`、`CASPT2_GPU_BUDGET` 和 `CASPT2_RESIZE`，按各态 `CASPT2_GPU_RESIDUAL` 与 `CASPT2_STATE` 确认设备执行。比较时间时分开报告 SMITH 全段与包含源项和 T 求解的 `CASPT2 energy evaluation`。

## 驻留求解的输入和输出

[阶段预算](../common/MEMORY.md#xms-联合导数的显存预算)在 T、顺序 λ 和批量 λ 的态并发调度之前确定每组上限。源项变换与求解依次使用该额度。各自还要检查当前可用显存、分母及布局。

T 与 λ 共用[扇区布局](../../../src/smith/caspt2/resident_layout.h)。七个扇区分别按物理块传输，每块只记录连续保留行和截断行的起点、行数与外层尺寸。设备上传时跳过截断行，下载时把这些行写成零。每次传输都检查物理跨度、保留行和三个外层轴的边界。残差作用前后的两个临时向量分别存放物理扇区和描述表，无需为重排再分配显存。保存回收向量时，先取 $Ax$，再加右端并做 Schur 回代。

通常仅当保留向量至少有 $2^{23}$ 个元素、每个物理扇区均能装入现有工作区，且截断行与描述表合计不超过保留数据的 $1/16$ 时启用。其余情况由主机打包。日志 `CASPT2_GPU_RESIDUAL` 的 `device_layout=1` 标记设备重排。`gpu_verify` 放开最小长度限制，用主机布局核对输入和完整输出。检查失败时保留原始右端，沿用现有求解回退。

### λ 初始源项正交化

单进程 SS-SR 联合导数的顺序和批量 λ 可将省略 aibj 的稀疏源项一次上传。[布局表](../../../src/smith/caspt2/resident_layout.h)按物理块记录原点与四个轴的步长，活性指标可跨块。设备按扇区组成矩阵，ARBI 和 AIRJ 分别交换虚轨道和闭壳层指标，按 $2/3$ 与 $1/3$ 合并。AIRS 的两种排列沿活性指标拼接。每个扇区用一次原生 FP64 矩阵乘法作用原有正交变换，ARBS 与 RISJ 同时乘 $1/\sqrt{2}$。结果按目标物理块顺序回传，主机再加缓存的对角项。

七个完整扇区共 $N$ 个元素、最大变换阶数为 $r$ 时，[设备实现](../../../src/smith/caspt2/cuda/residual.cu)使用 $2N+r^2$ 个双精度元素和一份块表，迭代前释放。通常要求 $N\ge 2^{26}$，分配前检查实时空闲显存的八成和每组显式预算。布局不符、显存不足、非有限结果或核验失败时用原始稀疏源项在主机重建。顺序 λ 直接从 T 写入缺省的 aibj 移位项。若 RIST 范数除以完整向量长度的平方根已达到原零源判据，可跳过整向量扫描，其余情况仍检查完整 RMS。

`gpu_verify` 放开规模门槛，以原主机正交化结果逐段核对七个扇区。`CASPT2_GPU_LAMBDA_SOURCE` 记录元素数、显存字节、时间、回退原因和核验计数。`init_src_orth` 还包含工作区、对角项和零源检查。[独立检查](../../../tools/gpu/research/caspt2/check_residual.cc)覆盖不同输入和输出排列、分块、预算不足、越界与非有限值。

### Schur 消元与回代

联合导数中，若 T 或顺序 λ 的外部双激发右端无法在迭代期间一直驻留，自动单态求解可在两个时段借用 [Krylov 子空间](../../../src/smith/caspt2/cuda/subspace.cu)。设每列长度为 $M$，容量为 $m$。第一次算子作用之前和收敛之后，首对解与像之外有 $2M(m-1)$ 个双精度元素可用。消元时在此放入 $(cv)^2$ 个外部右端元素。若迭代采用分片 Schur 作用，还需在相邻位置放入同样大小的完整收缩结果。这里 $c$、$v$ 为相关闭壳层和虚轨道数。

迭代可覆盖全部借用区。回代时再从原始主机右端上传一次，保留首列、其作用和收敛残差。该策略不缩短子空间，也不改变迭代面板宽度。显式显存限制、并发多态、已有回收初值或容量不足时沿用原路径。日志 `CASPT2_GPU_RESIDUAL` 中的 `schur_borrow=1` 标记借用，需结合 `reason` 和 `CASPT2_GPU_SCHUR` 判断是否完成。[独立检查](../../../tools/gpu/research/caspt2/check_residual.cc)在两次操作之间写入新的 Krylov 列，对照常驻右端的消元结果、外部解和最终残差，并检查过小和使用中的子空间拒绝借用。

[设备 Schur 作用](../../../src/smith/caspt2/cuda/schur.cuh)最先写入 ARBI 和 AIRJ。每对虚轨道面板 $(a,b)$ 有独立的 ARBI 输出。AIRJ 对 $b$ 累加，首项 $b=0$ 覆盖输出，此后按原顺序累加。对 $a>0$，首项来自互易面板 $(a,0)$。因此这两个扇区省去预清零，其他扇区仍单独初始化。回代只对收敛解乘分母，保留原始解。独立检查连续两次对同一向量施加完整和分片算子，核对两次结果逐元素相同。

当两种保留秩都不超过 16、闭壳层数为 16–64、虚轨道至少 32 且实测 FP64 吞吐与带宽之比低于 2 FLOP/byte 时，`schur_joint=1` 表示允许使用分块正向和伴随核。每个面板还需满足 $b$ 方向至少 16 列。短尾块、设备速率缺失或尺寸不符时仍调用 cuBLAS。

- 正向作用固定 $(a,j)$ 后，ARBI 与 AIRJ 的乘积有相同的输出指标 $(i,b)$。每个线程块用共享内存装入两对因子，在寄存器中分别用 FP64 累加，作差后一次写入 $32\times32$ 的面板。
- 伴随作用按两种保留秩分别选择最多 8、12 或 16 行的寄存器累加。ARBI 沿 $i$ 收缩，先连续读取 32 列外部面板，借助带填充的共享内存转置访问。AIRJ 沿 $b$ 收缩，相邻线程读取连续的 $(i,a,j)$ 元素。每个 $b$ 面板完成后按原顺序累加，面板内部的归约次序可能与 cuBLAS 不同。AIRS 的矩阵向量乘法不变。

两条路径均使用 FP64，不增加全局工作区。[固定残差对照](../../../tools/gpu/research/caspt2/check_residual.cc)用合成设备速率分别选择分块与 cuBLAS 路径，逐扇区对照完整作用，另按标量检查消元右端和回代。覆盖单行保留、不同秩、16 行上限、分片与短尾块交替、重复作用及尺寸越界回退。计时须结合 `exec_q` 和整程判断。

### λ 最终冗余基回变换

顺序 λ 在设备完成 Schur 回代以后，可用已有的 $D x$ 与各扇区保留行变换矩阵的转置恢复冗余基振幅。ARBS 和 RISJ 同时乘 $1/\sqrt{2}$，ARBI 与 AIRJ 直接回变换，aibj 由外部解乘对应分母得到。八个扇区按振幅的物理块顺序一次回传。设备端沿用原生双精度，独立主机实现和高条件数下的完整残差核验保留。

通常仅对保留向量长度 $M\ge 2^{26}$、未预分配冗余解且无回收初值的顺序 λ 尝试。设八个扇区合计 $N$ 个元素，需在首对解和像以外满足 $2N\le 2M(m-1)$，借用区先读完外部解，再用作重排输出。变换矩阵和块表交替使用迭代临时向量，无新增设备分配。布局不符、容量不足或展开失败时由主机回变换。`gpu_verify` 放开长度门槛，逐段核对结果并继续使用主机值。[独立检查](../../../tools/gpu/research/caspt2/check_residual.cc)以标量乘积对照非方阵变换与外部分母，同时检查解和残差。日志 `CASPT2_GPU_RESIDUAL` 的 `lambda_final` 和 `expansion_s` 标记设备展开与用时。该用时已计入 `update_print`，`final_red` 仅反映后续主机工作。

### λ 收敛表

同一类顺序 λ 的后续密度和位移导数仍需正交解与冗余解。若原始外部右端未缩放且子空间尾部有余量，设备可在原停止判据通过后计算八个扇区的收敛表，省去仅供打印的七扇区残差下载和主机分配。对扇区 $s$，计算 $(D_s P_s x_s)^\mathsf{T}(b_s+r_s)$。$D_s$ 使用分母视图的求和次序，$b_s$ 为 Schur 消元前的源项，$r_s$ 为收敛残差。ARBI 与 AIRJ 的 $P_s$ 分别为 $2I-P_v$ 和 $2I-P_c$，aibj 使用 $8I-4P_v$ 及零残差，其余均为单位阵。$P_v$ 和 $P_c$ 分别交换虚轨道和闭壳层指标。

迭代中将七扇区源项保留在原作用缓冲区，归一化逐元素读完下一方向后就地写入本轮作用的中间结果。回代时额外借用 $(cv)^2$ 个失效的子空间元素记录外部源项。点积完成后才复用该空间展开冗余解。借用不足时照常下载残差。独立主机八扇区残差核验仍按原条件执行。`gpu_verify` 保留残差下载和主机打印，并核对收敛表总和。[独立检查](../../../tools/gpu/research/caspt2/check_residual.cc)另按扇区核对八个标量。`lambda_summary` 标记设备计算，`sigma_saved_rows` 给出省去下载的保留行数，物理窗口还可能包含截断行。

## AIRS 与 ARBI 之间的交换项

驻留 T 和 λ 的[成对激发作用](../../../src/smith/caspt2/cuda/pairs.cuh)对每个闭壳层和虚轨道组合使用同一份活性–虚轨道 Fock 块。记单激发保留维数为 $r$，活性、相关闭壳层、虚轨道数为 $a,c,v$，令 $m=rcv$。交换项的正向作用可将 $cv$ 个 $r\times a$ 面板合并为 $m\times a$，一次乘以 $a\times v$ 的 Fock 块。每个线程把一个乘积元素加到原排列的 ARBI 输出，再把相应的反向输入写回同一地址。随后用一次 $m\times v$ 与 $v\times a$ 的乘法完成反向作用。两次乘积仍是 FP64，归约顺序可能改变。

当 $r,a\le16$ 且 $v\ge32$ 时，先检查已有临时区能否容纳 $m(v+2a)$ 个双精度元素。以驻留参考在同卡实测的带宽 $B$、FP64 吞吐 $P$ 和启动时间 $L$ 估算重排代价。仅在 $L+32mv/B<4amv/P$ 时合并。未测量、估算不合算或空间不足时保留原分批乘法。该判断不增加设备分配。`CASPT2_GPU_RESIDUAL` 的 `airs_flat=1` 表示选中合并路径，需结合 `reason` 检查是否完成求解。[固定残差对照](../../../tools/gpu/research/caspt2/check_residual.cc)用合成速率覆盖合并、空间不足和高吞吐时的分批路径，对七个扇区分别比较。

## 子空间与精度

[Krylov 初值回收](../../../src/smith/caspt2/solver_recycling.h)按参考态保存投影对角项和向量对 $(U,W)$，其中 $W=AU$，$W^\mathsf{T}W=I$。顺序与批量 λ 通过相同的算子、布局和投影检查后，以 $y=-W^\mathsf{T}g$ 构造 $x_0=Uy$ 和 $r_0=g+Wy$。若 $\lVert y\rVert^2<\lVert g\rVert^2/4$，则放弃该初值。其余情况根据残差和条件数判断是否已收敛、可继续求校正量或须放弃复用。求校正量时，顺序 λ 将 $r_0$ 归一化并保留其范数，批量 λ 使用原尺度。

设备按最多四个点积共读一列 Krylov 向量，按块选择尾组大小，每个点积保留原归约次序。无回收初值的顺序 λ 可以在设备消去并回代 aibj。批量 λ 符合规模与条件数要求时，用每个目标自己的权重读取公共外部右端。首次分配或求解失败时，主机为剩余目标统一恢复 Schur 右端，重新检查零源项。显式核验、回收初值和高条件数的批量求解保留独立主机投影。

在[分段精度](../common/PRECISION.md)下，先准备基底、Schur 扩展和右端，再用剩余的单态预算试选迭代乘积。快速档采用 14 模和 FP32 倒数预条件，末期切至 18 模与双精度预条件。若已采用过 14 模乘积，需在当前解上重算残差，清除旧算子对应的子空间。高精度档从第一步起就用 18 模与双精度预条件。[ARST 和 RIST 扇区](../../../src/smith/caspt2/cuda/triples.cuh)中，活性三指标与保留方向之间的正向和转置乘积各自对照 FP64，分别测时。每个方向按形状、指数范围和可用工作区选路，窄矩阵、精度不达标或无加速时保留原生乘积。其余扇区、投影、残差范数和主机验证仍用 FP64。`CASPT2_GPU_ITERATION` 对每次驻留求解记录实际采用的乘积次数、FP32 预条件步数、校正阶段的模数与调用次数、首次计时比及最差试算误差。试算加速比只描述单次乘积。

[V2 队列](../../../src/smith/caspt2/smith_v2_runtime.h)和驻留求解器使用同一份半正则 Fock 时，梯度的 Schur 路径可复用队列检查得到的非对角最大值。前提是通过最大值和 Frobenius 范数两项检查，使用缺省对角容差，且未显式限制设备容量。逐态 T 和批量 λ 均须独立检查对角元素与轨道能量。若使用队列的非对角界，λ 不从另一种算子恢复 Krylov 初值。日志见 `CASPT2_V2_DIAG`。输入阈值及最终残差判据保持不变。

自动并发时，常驻 Schur 的 T 和批量 λ 都在分配前检查设备可容纳的态数。λ 按本次子空间上限与 32 的较小值估算。同一态的不同右端依次复用工作区。显式指定态组、组内线程或设备预算时保留原调度。批量求解中仍可能有部分右端回到主机。

`CASPT2_RESIDUAL_TARGET` 记录输入和实际残差门限。`CASPT2_STATE`、`CASPT2_LAMBDA_STATE` 和 `CASPT2_GPU_LAMBDA` 分别提供逐态、顺序和设备批量证据。批量模式还应核对缓存命中和回退。并发时间之和只用于描述工作量。
