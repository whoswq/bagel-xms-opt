# SA-DSRG-MRPT2c 解析梯度与耦合

[能量程序](FLOW.md)在等权单重态 CAS 本征态子空间内构造二阶有效哈密顿量。解析程序对同一组方程求导。密度、振幅、轨道和 CI 响应都随几何改变。收缩模型的拉格朗日量和梯度见 [Park 的式 (56) 至 (61)](https://arxiv.org/pdf/2111.07253#page=13)。收缩版保留固定的参考子空间，不能因在子空间内对角化就删去 CI 对子空间外的响应。这里将能量程序的缩并转置，按目标矩阵元求伴随，再按下文约定构造态间耦合。有限差分仅用于核验。

## 从标准输入计算

用[开发说明](../DEVELOPMENT.md#sa-dsrg-mrpt2c-的能量与响应)中的同版参考驱动和锁。下例计算原输入的全部根、全部根对和全部笛卡尔方向，冻结数取自[清单](../../../examples/gpu/suite.json)。

~~~bash
mod=tools.gpu.research.dsrg
flock "$lock" python3 -B -m "$mod.driver" examples/gpu/fulvene/input.json "$work/fulvene-response" \
  --driver "$driver" --nfrozen 6 --scratch /dev/shm --cartesian \
  --backend cuda --integral-backend cuda --max-mib 1024
~~~

[参考驱动](../../../tools/gpu/research/mrci/reference.cc)的 `prepare-orbitals` 保留输入中的 GPU 积分流水、常驻 SCF 和 CASSCF 的 DF 复用设置。进程间只交换一次轨道、态能、CSF 列、行标记、AO 单电子矩阵和重叠等小数据。没有三中心积分或波函数历史的反复落盘。[导入器](../../../tools/gpu/research/dsrg/native.py)使用项目基组、坐标单位和实球谐顺序。检查 AO 算符、正交性、GUGA 顺序，再验证参考的驻定性和能谱。旧版完整导出可选 `check_df=True` 对照原始三中心积分。

`--cartesian` 使用原生 FP64。`--backend` 控制参考后的计算。`cuda` 要求设备，`auto` 可在设备或容量不足时转用 CPU。`--integral-backend` 独立控制参考后的 DF 和核导数，`cpu` 可配合 GPU 响应，显式指定 `cuda` 时需要 CuPy 和提供 Rys、动能及重叠导数接口的 GPU4PySCF。`auto` 优先使用设备积分。主机上的 PySCF 负责分子和基组定义，CPU 积分路径还用它求核导数。参考驱动仍要求 CUDA。

新目录内的 `result.json` 含 `reference_seconds`、`reference_bytes`、`input_and_adapter_seconds` 和每次独立求导的 `samples`。适配时间包括重建可微 DF 规范、准备响应算子和积分导数。第一遍可能包括编译。`--repeat` 复用同一份参考与响应算子，每遍重新计算能量和导数。JSON 把简并屏蔽的 NaN 写作 `null`。

### 指定终态和根对

只需要部分导数时，将命令中的 `--cartesian` 换成目标选项。索引从零开始，按二阶能量排序，不改变 CASSCF 的态数或权重。Python 入口为 `derivatives.cartesian(cp, roots=[0, 1], pairs=[(0, 1)], external=False)`。

| 请求 | 选项 | 右端数 |
| --- | --- | ---: |
| 基态梯度 | `--gradient 0` | 1 |
| 模型耦合 | `--pair 0 1 --model-only` | 1 |
| 模型耦合和一阶外部连接 | `--pair 0 1` | 2 |
| 两个梯度与模型耦合 | `--gradient 0 --gradient 1 --pair 0 1 --model-only` | 3 |

选定目标时，`roots` 对应梯度第一维，`pairs` 按指定的 bra、ket 顺序对应各态间量的第一维。未请求的列表为空。省略两个列表时保留全部矩阵。不给 `--model-only` 时另输出 `external_correction` 和 `nac_pt1`，若 $s=0$ 则外部项恒为零。无论请求多少个导数，都返回完整的二阶谱和本征向量。局部相位以每列绝对值最大的分量取正，跨几何仍需跟踪子空间与相位。

## 小分子独立对照

CPU 路径依赖 NumPy、SciPy、项目 GUGA 库。分子参考与积分导数另需 PySCF。以下例子与[冻核水测试](../../../tools/gpu/research/dsrg/test_response.py)使用同一几何。距离输入单位为 Å，位移、能量和输出采用原子单位。

~~~python
import numpy as np
from pyscf import gto
from tools.gpu.research.dsrg import derivatives, response

mol = gto.M(atom=[("O", (0, 0, 0)), ("H", (.85, .12, .48)), ("H", (-.74, .10, .55))],
            unit="Angstrom", basis="cc-pvdz", symmetry=False, verbose=0)
pt = response.reference(mol, nact=2, nelec_active=2, nstate=2,
                        auxbasis="cc-pvdz-jkfit", nfrozen=1)
cp = response.prepare(pt)
v = np.random.default_rng(42).normal(size=(mol.natm, 3))
v /= np.linalg.norm(v)
one = derivatives.direction(pt.data, cp.direction(v))
all_xyz = derivatives.cartesian(cp)
print(cp.info)
print(one["energies"], one["gradients"], one["nac"][0, 1])
print(all_xyz["gradients"], all_xyz["numerator"][0, 1])
~~~

参考优化用 PySCF 的轨道步和积分，CI 由完整单重态 GUGA 图求解。可传入已有正交轨道 `mo` 或邻近点 `seed`。`initial_spin` 仅控制初猜，例如扭转乙烯取 2，优化仍为单重态。调用方若已有解析响应，可直接传入 MO 数据和 `tangent`。后者的 `h1`、`df`、`ci`、`enuc` 是含参考响应的方向导数，`connection` 为包含移动 AO 的 $\langle\phi_p|\partial\phi_q\rangle$。只给固定几何的 NPZ 不足以构造核导数。

## 计算顺序与显存

| 阶段 | 程序与复用范围 |
| --- | --- |
| 参考与积分 | [cas_reference.py](../../../tools/gpu/research/dsrg/cas_reference.py) 可接收原生 CSF 或重新优化小分子。采用正定辅助度量的 Cholesky 规范，白化后的 MO 因子可一直留在设备。 |
| 响应矩阵 | [response.py](../../../tools/gpu/research/dsrg/response.py) 组织投影、冻核分界和轨道与 CI 交叉块。[cp_linear.py](../../../tools/gpu/research/dsrg/cp_linear.py) 负责分解、消元与原矩阵作用。 |
| 能量与求导 | [solver.py](../../../tools/gpu/research/dsrg/solver.py) 与 [adjoint.py](../../../tools/gpu/research/dsrg/adjoint.py) 共用 [Wick 生成器](../../../tools/gpu/research/dsrg/codegen.py)、GUGA 图和[闭壳对缩并](../../../tools/gpu/research/common/df.py)。在本次几何的预算内保留正向振幅，超出时从 DF 因子重算。 |
| 有效矩阵到参考变量 | [adjoint_density.py](../../../tools/gpu/research/dsrg/adjoint_density.py) 回传投影、密度与 CSF 变化。[adjoint_blocks.py](../../../tools/gpu/research/dsrg/adjoint_blocks.py) 回传阻尼振幅和分母。小张量按相同输出合并生成 CUDA 核，条件不符时使用原张量缩并。 |
| 核坐标 | [cp_adjoint.py](../../../tools/gpu/research/dsrg/cp_adjoint.py) 批量解伴随方程，[cp_nuclear.py](../../../tools/gpu/research/dsrg/cp_nuclear.py) 合并松弛密度、移动基组和积分导数。[derivatives.py](../../../tools/gpu/research/dsrg/derivatives.py) 组装能量、梯度、耦合分子和有定义的导数耦合。 |

设 $m$ 为模型态数。对称有效矩阵有 $m(m+1)/2$ 个独立目标，一阶外部连接有 $m(m-1)/2$ 个。在本程序的平行移动规范下，模型内 CI 旋转和活性轨道内部旋转都为零。因此完整笛卡尔导数只需 $m^2$ 个右端，和原子数无关。`method="forward"` 保留 CPU 逐坐标对照，单方向入口也可接收其他规范下的导数。

[积分导数](../../../tools/gpu/research/common/df_gradient.py)利用整体平移不改变积分这一恒等式。令 $I_{ijQ}$ 的三个指标分别属于中心 $A,B,C$，则 $\partial_C I_{ijQ}=-\partial_A I_{ijQ}-\partial_B I_{ijQ}$。交换 $i,j$ 即得到第二项，所以只保存一个主基导数张量。设备将点核作为额外的辅助函数，核吸引项和 DF 三中心导数共用同一组 AO 壳对和 Rys 调度。动能、重叠、核斥力和辅助度量导数也在 GPU 上计算。低显存时只保留单电子导数和度量导数，按需再生成三中心导数。核吸引项不支持有限核、赝势或 X2C，自动模式可转至主机积分路径。

设 $n$ 为 MO 数，$o$ 为闭壳与活性轨道总数，$D$ 为等权平均的自旋求和密度。DSRG 对 DF 因子的伴随量 $\bar B$ 在两个虚轨道 $v,w$ 上只有库仑项。令 $j_Q=\sum_{i,k\le o}B_{Qik}D_{ik}$，则 $\bar B_{Qvw}=j_Q\bar h_{vw}$。一阶外部连接的初始 $\bar h$、$\bar B$ 同时为零。冻核与 CP 响应只修改含占据或活性轨道的列，所以该式对松弛后的伴随量仍成立。

当 $2o\le n$ 时，[设备伴随](../../../tools/gpu/research/dsrg/adjoint.py)直接写入 $N_{\rm aux}\times n\times o$ 的矩形数组，$N_{\rm aux}$ 为辅助函数个数。轨道旋转用 $\sum_Q j_Q B_Q$ 恢复虚轨道项。计算 [Pulay 项](../../../tools/gpu/research/dsrg/cp_adjoint.py)后，再把占据到虚轨道的贡献并入转置位置。[三角求解](../../../tools/gpu/research/dsrg/cp_nuclear.py)每个目标只处理 $n o$ 列，另用一列求 $L^{-T}j$ 并在目标间复用。虚轨道权重只做一次 MO 到 AO 变换，CUDA 核在归约 AO 指标时同时补入虚轨道项和转置项。这是代数分解，不设奇异值截断。

其他 GPU 情况及一般 `Response.pullback()` 将两个 MO 指标对称化，每个无序对只做一次三角求解。CPU 保留完整张量作为独立对照。`df_seed_columns` 分别记录紧凑、通用 GPU 和 CPU 路径的 $n o+1$、$n(n+1)/2$ 或 $n^2$。`df_seed_bytes` 是一批 DF 伴随量实际分配的最大字节数，整批显存另含振幅、响应与积分工作区。

`--max-mib` 约束分阶段数值工作区，CUDA 上还按可用显存限制批量。先减小每批右端数，单列也无法与导数缓存同时放下时，设备按辅助壳组重算，主机积分路径从内存分块上传。完整 MO 因子、轨道 Hessian、必要的活性密度和最小工作区仍须容纳。超限会拒绝或按后端选项回退。进程、设备上下文、内存池和库工作区另计。

核对 `info` 中的 `df_backend`、`integral_backend`、`factorization`、`rhs_block`、`batches`、`regenerated_panels` 和 `worst_cp_residual`。`setup_h2d_bytes`、`stream_h2d_bytes`、`seed_h2d_bytes` 是响应工作区显式上传计数，后两项在同一响应对象上累加。`graph_bytes` 单列共享 CSR 大小。`result_d2h_bytes` 只计回传的独立笛卡尔分量。库内部、图的建立、标量诊断和小模型矩阵另计，不能把这些字段当作总 PCIe 流量。

### 目标间的共用项

设 $R$ 为有效哈密顿量的本征向量矩阵，$r_i$ 为其第 $i$ 列。对称目标 $S$ 反传的是 $\mathrm{Tr}(S^T H_{\rm eff})$。取一个所需的对角目标 $r_i r_i^T$ 为基准，其余梯度用 $r_j r_j^T-r_i r_i^T$ 产生，再在最终的笛卡尔向量上加回基准。态间目标为 $(r_i r_j^T+r_j r_i^T)/2$。所有差和非对角目标的迹都为零。闭壳对标量与平均三阶密度的直接导数因此只做一次，单独求耦合时完全省去。三体算符降阶到一、二阶密度的项仍参与求导。

三阶密度的伴随含有两个有序生成元作用在参考列上的乘积。用 $[E_{pq},E_{rs}]=\delta_{qr}E_{ps}-\delta_{ps}E_{rq}$ 将两种顺序合并，交换引起的低阶项单独缩并。令 $a$ 为活性轨道数，$k=a^2$，GPU 分块生成 $k(k+1)/2$ 个乘积，原有有序路径用于主机和小工作区。该恒等式与点群无关。

## 核响应与阻尼函数

[参考响应](../../../tools/gpu/research/dsrg/response.py)将独立轨道变量和模型空间外的 CI 变化合在一个实对称方程组中。令 $C$ 为模型列，$Q$ 为正交补，固定 $C^T\partial C=0$，求 $\partial C=QX$。CI 块作用与 $Q^TH_\mathrm{CAS}QX-XC^TH_\mathrm{CAS}C$ 成正比。无需除以模型内的根间能隙。各坐标共用同一个响应算子，并检查每次的线性方程残差。冻结核按闭壳 SA Fock 本征值划分，单独求冻结与其余双占之间的旋转。

轨道 Hessian 采用同一指数参数化。两个方向 $U,V$ 在零点的二阶项为 $(UV+VU)/2$，因此只对 Kronecker 项中的广义 Fock 取对称部。轨道梯度、CI 子空间残差和最终 Hessian 的对称性分别检查。

在显式正交补可用时，当三个子问题的立方工作量之和不超过原矩阵一半时，单卡优先消元。令 $A,B$ 为轨道和交叉块，$D$ 为上面的 CI 作用。分别对角化正交补和模型中的小哈密顿量，就能在共同本征基中用外部能隙作用 $D^{-1}$。只需构造 $T=D^{-1}B^T$ 和 $S=A-BT$，不用展开完整的 CI Kronecker 矩阵。若外部间隔太小，或用逆矩阵范数得到的全系统条件界无法保证原来的阈值，就在预算内恢复完整分解。超出预算则明确报告。每个右端仍用原始的 $A,B,D$ 检查残差。`singular_lower_bound` 是下界，`min_singular_value` 仅在完整分解时给出。

移动 AO 时包括重叠导数、单电子核导数、三中心积分的两个主基中心和辅助中心，以及辅助度量导数。采用满秩 $J=LL^T$，从 $L^{-1}(\partial J)L^{-T}$ 的下三角和半对角得到 $L^{-1}\partial L$。每个无序 AO 对先解一次三角方程，恢复两个对称位置，再做 MO 变换。由此避免辅助度量把两次 MO 缩并的舍入差放大。核排斥只贡献对角元。

[振幅程序](../../../tools/gpu/research/dsrg/tangent_blocks.py)固定中心几何的半正则基，将分母视作各指标 Fock 块的带符号 Kronecker 和 $D$。对 $f=r_s$ 或 $z_s(d)=\exp(-sd^2)$ 使用矩阵函数的 Fréchet 导数

$$ \partial[f(D)V]_\alpha=f(d_\alpha)\partial V_\alpha+ \sum_\beta f^{[1]}(d_\alpha,d_\beta)(\partial D)_{\alpha\beta}V_\beta. $$

两索引仅能有一个轨道不同。在重根处 $f^{[1]}(x,x)=f'(x)$，尤其 $r_s'(0)=s$。指数分差用 `expm1` 和连续极限实现。单激发的活性旁观项同时求 $[F_{uu},\gamma]$ 两个因子的导数。半正则轨道的任意内部简并不需要求本征向量导数。

[正向对照](../../../tools/gpu/research/dsrg/derivatives.py)将 $C$ 与 $\partial C$ 拼为一组 CSF 列，从两个交叉块获得跃迁密度导数。对每个扇区复用能量生成器，分别缩并 $\partial M\,T$ 与 $M\,\partial T$。还要对三体标量和降阶产生的全部密度乘积求导。逐坐标入口只计算一次 2h2p 标量对占据 DF 因子与闭壳、虚轨道 Fock 块的导数，再与各方向缩并。单方向入口保留完整振幅求导作对照。

### 大活性空间的投影响应

[工作区估算](../../../tools/gpu/research/dsrg/cp_workspace.py)按各阶段峰值和设备余量选路。若显式补空间或交叉密度放不下，取 $P=I-CC^T$，直接使用原 CSF 坐标 $X=PX$。这条路径不保存 $Q$、完整 CI 哈密顿量或所有补空间的二阶跃迁密度。令 $A$ 为轨道 Hessian，$B$ 为混合导数，$H$ 为活性哈密顿量，$e=C^T H C$。等权方程的作用为

$$ (u,X) \longmapsto \left(Au+BX,\ P\left[B^T u+\frac{2}{m}(HX-Xe)\right]\right). $$

[投影程序](../../../tools/gpu/research/dsrg/cp_iterative.py)复用 [GUGA 作用](../../../tools/gpu/research/nevpt2/invariant/csf/sigma.py)。双占列经一阶跃迁密度分解。活性列先算 $M_k(t)=\sum_{lm}(tk|lm)E_{lm}C$，再施加 $(E_{ik}+E_{ki})/2$，保留两项有序收缩修正。按参考根和非活性轨道分块。只有已收敛的响应向量需要恢复松弛二阶密度。直接分解时若先缩并占用更少，也复用这组混合导数再投影到 $Q$。

轨道 Hessian 用 $\Gamma_{ijkl}=D_{ij}D_{kl}-D_{il}D_{kj}/2+\lambda_{ijkl}$ 分解。只要有一个双占指标，$\lambda$ 即为零。先收缩密度和 DF 因子，再将四指标密度的缩并限制在活性空间。若活性对数已经接近全部占据对数，直接收缩完整密度。冻核边界只需要双占 Fock 子块，其库仑、交换和对角化无需构造四指标张量。

右端较多且轨道块较小时，可以只分解 $A$，对 $P(D-B^T A^{-1} B)$ 迭代并回代。这和上面消去 CI 块的直接分解方向相反。`factorization=projected_csf` 且 `factor_order=0` 表示未分解轨道块。[窄矩阵乘法](../../../tools/gpu/research/common/panels.py)按形状、转置方向、设备和内存选择库函数或分块核。在同一响应对象内复用选择。最终用原联立方程检查每一列的相对残差，门限为 $10^{-10}$，分母取 $\max(1,\|b\|)$。

### 联合方程的非正曲率

[投影迭代](../../../tools/gpu/research/dsrg/cp_iterative.py)先用预条件共轭梯度法求解。若某些右端出现非正或接近零的搜索曲率，或在步数上限内未收敛，仅将这些列送入对称最小残量法（MINRES）。轨道块 $A$ 奇异时，轨道和 CSF 的联合方程仍可能有唯一解。例如 $H=\left(\begin{smallmatrix}0&1\\1&1\end{smallmatrix}\right)$ 和 $b=(1,0)^T$ 在第一步出现零曲率，联合解为 $(-1,1)^T$。

令 $P$ 保持轨道分量并对 CI 分量左乘 $I-CC^T$。以 $S$ 表示正对角预条件算子的平方根，$T=PS$。对已投影的右端求 $T^T H T z=T^T b$，以 $Tz$ 还原解。递推只保留相邻的两个 Lanczos 方向和两个解更新方向，不保存整段迭代历史。对底层矩阵的作用仍由同一套轨道及 CSF 代码完成。若 MINRES 失败且尚未消元，继续尝试轨道消元。最终在原方程上按右端检查残差。`minres_rhs` 和 `minres_steps` 分别记录送入后备求解器的列数和批量步数，后者计入 `krylov_steps`。

[独立测试](../../../tools/gpu/research/dsrg/test_cp_iterative.py)覆盖零曲率、混合右端、非定号矩阵、投影约束、转置作用和不相容方程。若整个约束系统奇异而右端相容，残差小不能保证导数唯一。投影迭代不给出完整矩阵的最小奇异值。

## 耦合及简并约定

令 $H$ 为输入根基底中的有效矩阵，$R$ 的列为二阶本征向量，$E_i$ 升序。模型基连接为

$$ \Omega=C^T\partial C+\sum_{uv}\gamma_{uv}^{IJ}\langle\phi_u|\partial\phi_v\rangle,\qquad K=R^T(\partial H+[\Omega,H])R. $$

上式的 $\gamma^{IJ}$ 为活性跃迁一阶密度，实数双占轨道的迹连接为零。改变参考根规范会同时改变 `mixing` 和 `connection`，两项合成的 $K$ 保持协变。根相位单独改变时，相应非对角元也改变符号。

| 输出 | 含义 | 单位 |
| --- | --- | --- |
| `gradients` | $K_{ii}$，非简并态核梯度 | $E_h/a_0$ |
| `mixing`、`connection` | $R^T\partial H R$ 与 $R^T\Omega R$ | $E_h/a_0$、$a_0^{-1}$ |
| `numerator` | 对称的 $K$，非对角元为模型态间耦合分子 | $E_h/a_0$ |
| `nac` | $d_{ij}=\langle i|\partial j\rangle=K_{ij}/(E_j-E_i)$ | $a_0^{-1}$ |
| `external_correction` | 一阶外部波函数引起的附加连接 | $a_0^{-1}$ |
| `nac_pt1` | 模型导数耦合加上一阶外部连接 | $a_0^{-1}$ |

`cartesian` 的最后两维为原子与笛卡尔分量。若 $|E_j-E_i|\le$ `gap_tol`（默认 $10^{-8}\,E_h$），`degenerate` 标记对应根对，两种导数耦合的非对角元都返回 NaN。对角导数耦合取零。在交叉点应使用整个简并块，单个对角元依赖所选基。给定方向的能量斜率由相应 $K$ 子块的本征值给出。两态分支平面由 $K_{11}-K_{22}$ 和 $2K_{12}$ 张成。

[Park 与 Shiozaki 对多态微扰波函数的讨论](https://arxiv.org/pdf/1701.02259#page=5)区分模型态混合、参考变化和外部振幅。这里约定一阶波函数为 $(1+T^{(1)})\Phi R$。以 $P$ 为 CAS 投影，$S=\sum_{pq}\langle\phi_p|\partial\phi_q\rangle E_{pq}$，用单激发左因子生成 $Z=PS(1-P)T^{(1)}P$ 的模型矩阵。一阶外部连接为 $R^T(Z-Z^T)R$。处于固定轨道基的振幅导数作用仍在 CAS 外，与参考正交。该选项不含二阶波函数、归一化的二阶项或 $\langle T|\partial T\rangle$。`numerator` 与 `nac` 均对应收缩模型态。

## 已测范围与限制

- [振幅单测](../../../tools/gpu/research/dsrg/test_tangent_blocks.py)核对零分母、重根、轨道旋转与独立的矩阵指数导数。[矩阵单测](../../../tools/gpu/research/dsrg/test_derivatives.py)覆盖八扇区、冻结核、无闭壳、根规范变化、简并保护与完整小图上的一阶外部连接。
- [分子测试](../../../tools/gpu/research/dsrg/test_response.py)覆盖冻核、非半满单重态和跨几何重叠。另在扭转乙烯检验多步长能量差分、移动 CSF 重叠、外部一阶项及交叉点的分支平面。实测保存在本地，待裁定。
- [伴随单测](../../../tools/gpu/research/dsrg/test_adjoint.py)核对各变量的内积恒等式、两种积分导数和主机与设备结果。[线性代数单测](../../../tools/gpu/research/dsrg/test_cp_linear.py)另查非驻定指数二阶导数、简并模型、不可消元时的回退和 JSON 掩码。标准分子按相同参考比较。独立参考的态间量需要先对齐根及相位。
- 标准水、富烯、环氧乙烷、噁唑和反式二苯乙烯已计算全部梯度与根对，并核对指定目标。水与环氧乙烷有完整分解对照，富烯另核对主机伴随与低显存重算。后两种十轨道活性空间以投影联立方程、轨道消元及不同收缩次序交叉核对，缺少独立程序的全导数对照。开发结果待裁定。
- 这条解析路径限实数等权单重态、全电子分子、完整 MO 和正定辅助度量。轨道 Hessian、活性密度和部分非闭壳振幅仍限制规模。冻结分界简并、已识别的奇异分解或原方程不收敛时拒绝结果。该入口是独立研究驱动，未接入通用 BAGEL 梯度任务和核动力学。
