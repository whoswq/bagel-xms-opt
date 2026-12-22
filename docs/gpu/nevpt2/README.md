# 逐态强收缩 NEVPT2

研究锥形交叉或近简并态混合时，使用 [Python 多态 Dyall 原型](../../../tools/gpu/research/nevpt2/invariant/README.md)。[论文与复算](../../../papers/spin-scalar-dyall/README.md)给出[自旋标量二阶](../../../tools/gpu/research/nevpt2/invariant/scalar/README.md)、[三阶扩展和伴随导数](../../../tools/gpu/research/nevpt2/invariant/cubic/README.md)，以及与[全 CI](../../../tools/gpu/research/nevpt2/invariant/fci_set/README.md)和 [XMS-CASPT2](../../../tools/gpu/research/nevpt2/invariant/performance/scaling/README.md)的对照。下文的 BAGEL 输入仍逐根计算二阶能量。

本版优化 [BAGEL 的实数 DF-SC-NEVPT2 能量](../../../src/pt2/nevpt2/nevpt2.cc)。给定同一参考态，保持原有冻结空间、半正则轨道、Dyall 分母、密度拟合和范数阈值。程序逐根调用，默认仍走原始 CPU 路径。首次使用建议先在小体系比较四个后端，再按[实测阶段耗时](../../../tools/gpu/research/nevpt2/README.md)选择后端。

## 如何运行

已经用 `save_ref` 保存 CASSCF 参考态时，可以直接在含有 `ref.archive` 的目录运行下列输入。示例选择从零编号的第一个根。省略 `ci_basis` 和 `csf_table` 时使用行列式。指定 CSF 时，表必须与单重态活性空间匹配。

```json
{
  "bagel": [
    {"title": "load_ref", "file": "ref"},
    {
      "title": "nevpt2",
      "istate": 0,
      "ci_basis": "csf",
      "csf_table": "cas6.bgcsf",
      "nevpt2_opt": {"backend": "projected", "profile": true}
    }
  ]
}
```

| `nevpt2_opt.backend` | 活性部分 | 外部轨道部分 |
|---|---|---|
| `reference` | 原始 3、4 阶约化密度矩阵及手写收缩 | 原始 MP2Cache 和逐任务循环 |
| `blocked` | 保留四阶密度，生成双空穴密度，并行计算 A3 和 A3t | CPU 分块计算全部八个扇区 |
| `projected` | 以双电子积分加权的投影替代完整四阶密度 | 同上 |
| `cuda` | 同 `projected`，可另开 `gpu_gram` | 单卡计算五个无撇扇区，CPU 批量计算带撇扇区，可复用设备端预收缩 |

- `profile` 默认为 `false`。开启后用 17 位有效数字输出 `NEVPT2_RESULT`。扇区顺序固定为 `(+0), (+1), (-1), (+2), (-2), (+1)', (-1)', (+0)'`。参考路径把八项合计记入 `external`，比较组装时间时各后端都取 `external + primed`。
- `verify` 默认为 `false`。在投影路径上启用时，额外按参考算法构造完整四阶密度，逐张量检查 3-RDM、双空穴密度、A3 和 A3t。超限会终止本次计算。该模式只适合验证，耗时和内存不能用于宣称投影路径的性能。
- `gpu_gram` 仅对 `cuda` 生效，默认为 `false`。开启后将三阶密度和加权投影所需的矩阵乘移至 GPU。开启计时时，`NEVPT2_CUDA_GRAM` 报告设备缓冲字节数和包含组态行生成、传输的时间，已计入 `rdm`。设备预算不足或计算出错时，`NEVPT2_GRAM_FALLBACK` 表示这两项由 CPU 从头重算，外部扇区仍可使用 GPU。
- `tile` 指定分块宽度，默认 0 由后端选择。`device_mib` 限制显式设备缓冲，默认 0。实际可用上限还受空闲显存的 80% 限制。CUDA 上下文和库的私有工作区另计。通过 `CUDA_VISIBLE_DEVICES` 选择一张卡。
- 可在 GPU 的 `molecule → hf → active_guess → casscf` 后接 `save_ref` 或 `nevpt2`。默认保留主机 DF，也可开启下述交接。只载入归档时，单独指定 `nevpt2_opt.backend` 即可。参考态和微扰的设备选择相互独立。
- 复数和多 MPI 进程保留原有路径。CPU 构建、设备空间不足或 GPU 算子失败时，整组五项在 CPU 重算，日志给出原因。审计按实际后端判定。CSF 向量往返相对残差超过 $10^{-12}$ 时改用行列式。无效的 CSF 表直接报错。

## 在同一进程内交接 CASSCF 和 NEVPT2

在已经启用单卡 DF-RHF 与 DF-CASSCF 的输入中，把下列块直接放在 `casscf` 后面。示例的 CSF 表对应单重态 CAS(6,6)。其他活性空间使用其自身的表。无需写出参考态。

```json
{
  "title": "nevpt2",
  "istate": 0,
  "ci_basis": "csf",
  "csf_table": "cas6.bgcsf",
  "nevpt2_opt": {
    "backend": "cuda",
    "reuse_df": true,
    "gpu_gram": true,
    "ozaki": "auto",
    "profile": true
  }
}
```

- `reuse_df` 默认关闭。[交接条件](../../../src/casopt/pt2_handoff.h)要求单进程、相邻两步、相同几何和拟合基组、`device_mib=0`，且 CASSCF 实际生成了白化的三角 DF 存储。CPU CASSCF 配合 `backend=projected` 也能使用该存储。中间插入 `save_ref`、更换拟合基组、指定独立显存上限或载入归档时，改用主机 DF。多个微扰块只有第一块能消费这次交接，程序会为其余块保留主机积分。
- 使用 `molecule.gpu.reuse_cas_df` 让 RHF 尝试直接向 CASSCF 交接。即使这步不满足条件，CASSCF 仍可把自己构造的白化张量交给微扰。核对 `NEVPT2_HANDOFF` 的 `store`、`host_ao` 和 `vi_download`。其中 `store=device` 表示复用 CASSCF 设备存储，`host_ao=0` 表示没有完整的主机 AO 三指标块。原始 CPU、复数和多进程仍按原路径执行。
- `gpu_gram=true` 时默认允许 `gpu_csf=true`。只有稀疏激发表和单激发向量能放入预算且上传量小于传输双激发行块时才启用。设为 `false` 可强制从 CPU 提供行块。检查 `NEVPT2_CUDA_GRAM` 的 `device_csf`、设备行数 `tile` 及 `h2d`、`d2h` 字节数。此前的 `NEVPT2_GRAM tile` 是主机行块上限。
- `nevpt2_opt.ozaki` 可取 `off`（默认）、`auto` 或 `prefer`。前者使用原生 FP64 计算外部和投影 Gram。后两者为外部扇区启用自适应分块，并在活性轨道对数不超过 256 时融合打包、两次二次型与能量归约。Fock 和 DF 变换沿用 CASSCF 设备对象的精度设置，由 `molecule.gpu.ozaki2` 独立控制。需要全程原生精度时两处均应关闭。
- 启用 [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) 的 CUDA 构建可通过 [Ozaki II](https://arxiv.org/abs/2504.08009) 的 18 模数算法使用 INT8 Tensor Core。对符合尺寸、设备能力和工作区要求的形状，`auto` 比较首块的事件计时，并用两条路径的完整输出检查 Frobenius 误差。只有更快且通过的形状才选 Ozaki II。`prefer` 扩大试算范围，允许通过检查但更慢的形状。每个形状首次比较，后续块检查输入数值范围。首块验证不保证所有后续块误差，仍须检查最终能量。
- `NEVPT2_GEMM` 记录外部收缩，`NEVPT2_CUDA_GRAM` 的矩阵乘计数只覆盖合并的主 Gram。`ozaki` 和 `fp64` 为实际采用的次数，`probes` 为试算形状数，`rejected` 为数值未通过的形状数，`ratio` 是第一个试算块的原生耗时除以模拟耗时。零次命中不代表计算失败。完整设备路径及计时见[融合实测](../../../tools/gpu/research/nevpt2/FUSION.md)。

### 交接后哪些工作仍须重做

态平均 CASSCF 收敛后，仅传递与电子态无关的 DF 存储。微扰用根 `istate` 的密度重新构造 Fock，对闭壳层和虚空间分别对角化，截断冻结轨道后才开始[合并变换](../../../src/multi/casscf/cuda/df/nevpt2.cuh)。两块原有的响应缓冲先存放半变换和完整变换，再把 VI 与 AX 因子排成外部扇区需要的顺序。其余 CASSCF 缓冲在微扰 Gram 分配前释放。若 $a^2\leq Q$，带撇的零阶扇区直接接收两块压缩乘积，省去大块 VI 的设备到主机回传。外部五项需要回退时才按需取回 VI。

对实数优化路径，交换型有效 Fock 只需活性区内及活性到虚轨道的矩阵元。复用已有的 $L_{Qtb}$ 和 $L_{Qtx}$ 计算 $F'_{bx}=F^{\rm core}_{bx}-\frac12\sum_{Qt} L_{Qtb}L_{Qtx}$，其中 $t,b$ 是活性轨道。由此消去整次 AO 交换构造和一轮半变换。

## 从微扰图确定可共享的计算

将参考态记作 $|0\rangle$。对每个由激发类和外部轨道编号共同确定的子空间 $l$，设 $|\phi_l\rangle=P_l H|0\rangle$，$N_l=\langle\phi_l|\phi_l\rangle$，$D_l=\langle\phi_l|H_D|\phi_l\rangle$。强收缩能量的基本形式为

$$ E^{(2)}=\sum_l \frac{N_l}{E_0-D_l/N_l}. $$

原程序把轨道能从 $D_l$ 中分离，各扇区的粒子、空穴符号和简并因子不同。可在分子和分母之间共用积分、布局和密度作用。只有算完各自的比值才能沿外部编号归约。分块时保留对角权重相对于阈值判断的先后次序，沿用原程序对 `(+1)'` 不设范数截断的约定。强收缩的子空间定义见 [Angeli 等的原始推导](https://doi.org/10.1063/1.1515317)。

### 活性轨道数增加时

[原始 FCI 路径](../../../src/ci/fci/fci_rdm.cc)计算正规序双激发列 $B$ 的完整 Gram 矩阵，再展开成八指标数组。[A3 和 A3t](../../../src/pt2/nevpt2/nevpt2_mat.cpp) 只需要与双电子积分收缩后的六指标结果。参照 [NEVPT2 和 CASPT2 中插入 CASCI 恒等算符的方法](https://doi.org/10.1063/5.0072129)，先构造

$$ Z_{I,ac}=\sum_{def} V_{de,fa} B_{I,\{df,ec\}},\qquad G=B^{\mathsf T}Z. $$

这里 $I$ 遍历完整行列式或 CSF，$n$ 是活性轨道数，$p=n^2$，$h=p(p+1)/2$。将 $B^\mathsf{T}B$ 的 $h\times h$ 结果改为 $h\times p$。若输入积分与其转置有差异，另以 $V_{fa,de}$ 为权重同时形成第二个投影，保留实际积分方向。两种方案都按行分块构造 $B$，不生成完整 4-RDM 或 ARDM4。按 192 MiB 规划的工作块只覆盖 $B$、$Z$ 和打包缓冲，其余密度、单激发向量及积分另计。

| $n$ | 单个完整四阶密度 | 单个投影 $G$ | 两个投影合计 |
|---|---:|---:|---:|
| 6 | 12.81 MiB | 0.18 MiB | 0.37 MiB |
| 7 | 43.98 MiB | 0.46 MiB | 0.92 MiB |
| 8 | 128.00 MiB | 1.02 MiB | 2.03 MiB |
| 10 | 762.94 MiB | 3.85 MiB | 7.71 MiB |
| 12 | 3280.50 MiB | 11.47 MiB | 22.94 MiB |

表中是 FP64 数组的精确容量换算。总内存还取决于组态数、DF 维度和活跃缓冲。投影仍随组态数增长。对 SC-NEVPT2，单电子 Fock 加权的 `rdm34f` 不包含这里所需的全部双电子权重。

[生成器](../../../tools/sequant_pass/nevpt2/README.md)先做正规序变换，再利用实数同态的成对置换和左右转置。它处理六项四阶图、自旋因子和低阶修正。移动非正规序算符时必须保留对易子。将三阶项与四阶项共同化简后，单投影和双投影分别计算 18 和 22 组低阶项，其中一组积分迹的外积融入投影写回。最大算术阶数为 $O(n^8)$，共用 $n^6+n^4+n^2$ 个双精度数，各线程还按 L2 容量分配打包缓冲。

原始六项对六个自由指标和三个求和指标循环，直接收缩需要 $O(n^9)$ 次运算。对相同的 $R$ 个组态行，完整 Gram 上三角需 $Rh(h+1)/2$ 次乘加。若投影方向数为 $d$，则积分加权和两个因子的乘积总计 $Rdp(n^3+h)$ 次乘加，另加生成的低阶修正。`generate.py --cost 12 226512` 可按 RPSB6 的实测组态行数查看两项成本。实际速度还受构造双激发列与访存影响。

### 外部轨道数增加时

[CPU 路径](../../../src/pt2/nevpt2/blocked.h)用三指标矩阵乘替换逐轨道对的小矩阵分配。对 `(-1)` 同时保留交换相关的两个方向，对 `(-2)` 按 $n^2$ 行合并多列。三个带撇扇区在循环外排好密度指标，用矩阵乘同时处理一批活性向量。

[CUDA 路径](../../../src/pt2/nevpt2/cuda/external.cu)把同一虚轨道块中的 $B_{Q,ri}$ 和 $B_{Q,ar}$ 横向拼接。两块的 Gram 矩阵同时供 `(+0)`、`(-1)`、`(-2)` 使用。另以 $B_{Q,ai}$ 生成 `(+1)`、`(+2)`。显存充足时保留所有三指标列，受限时保留两个分块。每个分块只传回归约所需的部分和。零相关闭壳层时只需计算 `(-2)` 和 `(-1)'`。默认没有根据体系名、显卡型号或活性轨道数硬切换后端。

## 通用生成器和后续路线

Chenchen Song 的工作展示了如何用支持子空间分解组织 XMS-CASPT2 的外部空间计算，并将其与张量超收缩结合，另有无自旋形式的推广，见 [2020 年论文](https://doi.org/10.1063/5.0007417)和[2024 年论文](https://doi.org/10.1063/5.0192478)。本版借鉴按算子和子空间组织收缩的思路，保留 SC-NEVPT2 自身的分母。两种方法的能量无须相等。

[共享生成器](../../../tools/sequant_pass/mrpt/README.md)把自旋求和、反对易、精确有理系数和指标类型保存在同一层。参考 [Valeev 团队的 SeQuant](https://arxiv.org/abs/2511.09943)和[张量收缩公共子表达式消除](https://www.ece.lsu.edu/jxr/Publications-pdf/iccs06.pdf)，对相同的不可变输入、轨道空间和条件分支共用乘积，保留每个消费者的独立写回。当前已接入 NEVPT2 双空穴密度和四阶图。CASPT2 的 Gamma92 及三条 SMITH 队列用于交叉验证。下一步应在实际多块输入上记录各节点的乘加次数、重排字节、存活区间与实测时间，按峰值内存比较缓存和重算。跨迭代重用时必须把参考态、振幅版本和轨道变换纳入缓存有效性检查。

[GPU Gram 实现](../../../src/pt2/nevpt2/cuda/gram.cu)将单激发向量 $D$ 与两个加权投影合为一次 $B^\mathsf{T}[Z,Z_t,D]$。共享单激发的转置，设备端直接生成双激发行块。借鉴 [Valeev 等的分块任务组织](https://arxiv.org/abs/1504.05046)，按数据依赖区分可常驻的因子和逐块消费的临时量。当前实现使用单卡顺序流。CPU 生成器按指标排列决定打包和写回，GPU 按缓存、并行度、可用显存与实测时间选路。[目标机探测程序](../../../tools/sequant_pass/nevpt2/README.md)提供可选的编译参数，普通构建无需额外探测。

### 会改变结果的研究分支

| 方向 | 研究价值 | 需要独立验证的误差 |
|---|---|---|
| THC 或截断低秩分解 | 降低大外部空间中积分构造和访存成本，先试 `(+0)` | 扫描分解秩和拟合阈值，比较积分残差、分项、相关能、激发能和近简并根序。单独检验分母拟合 |
| 局域化、局域域截断和 PNO | 有空间局域性时减少远距离轨道对，可借鉴[局域虚轨道 NEVPT2](https://pubmed.ncbi.nlm.nih.gov/37094010/) | 分开测轨道旋转、域截断和 PNO 占据数截断，核对解离曲线、片段可加性和多根态平衡 |
| 部分收缩或非收缩、累积量近似 | 分开研究收缩误差与高阶密度近似的成本 | 小空间逐项与各方法的独立实现对照，报告相对强收缩结果的偏移、态间能隙和势能面连续性 |

这些实验各自需要科学误差预算。原有等价加速仍按[项目验收规范](../VALIDATION.md)判定。
