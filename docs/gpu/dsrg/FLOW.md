# SA-DSRG-MRPT2c 能量、核梯度与态间耦合

[单点程序](../../../tools/gpu/research/dsrg/__main__.py)从等权实数单重态的 CSF 参考出发，用共同的态平均密度构造二阶有效 Hamiltonian。下标 c 表示在给定的 CAS 本征态子空间中对角化。能量和[解析核响应](RESPONSE.md)均可在 CPU 或单卡上计算。独立研究驱动从 BAGEL 的压缩 CSF 参考出发，保留全部输入模型态。

| 输入与目标 | 入口 | 数据流 |
| --- | --- | --- |
| 固定 MO 的单点能量 | [__main__.py](../../../tools/gpu/research/dsrg/__main__.py) | 已白化因子与 CSF 列，直接计算有效矩阵 |
| 从标准输入计算能量 | [driver.py](../../../tools/gpu/research/dsrg/driver.py) | 一次完整 AO 导出，矩形 DF 变换后进入共用能量程序 |
| 从标准输入计算能量、梯度与耦合 | [driver.py --cartesian](RESPONSE.md#从标准输入计算) | 只导出轨道与参考等小数据，按可微规范重建 DF。正向中间量留给伴随程序 |

## 输入和复现

从仓库根目录使用[与 MR-CISD 相同的 NPZ](../mrci/FLOW.md#csf-输入和复现)。主机需要 Python、NumPy、SciPy 和 C++17 编译器或已编译的 GUGA 库。可选单卡使用 CuPy。输入为白化的实对称 MO DF 因子、全 MO 一体积分、冻结轨道数、核排斥和 BGCSF01 顺序的正交 CSF 列。无需上一阶段的 CI 解。丁二烯和苯分别使用输入的三根和四根，增加 MR-CISD 跟踪根不改变传给本方法的参考。每次计算请指定新的输出文件。

```bash
mod=tools.gpu.research.dsrg
python3 -B -m "$mod.codegen"
python3 -B -m unittest discover -s tools/gpu/research/dsrg -t .
BAGEL_TEST_CUDA=1 flock "$lock" python3 -B -m unittest discover -s tools/gpu/research/dsrg -t .
flock "$lock" python3 -B -m "$mod" "$work/ref/reference.npz" "$work/dsrg.json" \
  --backend cuda --s 0.5 --max-mib 2048
```

流参数 $s$ 的单位为 $E_h^{-2}$，默认 0.5，沿用 [Li 和 Evangelista 的态平均研究](https://doi.org/10.1063/1.5019793)中的一个取值。所有模型态共用一个参数。令 $s=0$ 可检查 CAS 极限。`backend=cpu` 使用主机，`cuda` 要求设备，`auto` 在设备不可用或容量不足时可回退。`max-mib` 约束分阶段工作区，整个进程还包括输入、GUGA 图、密度、设备内存池与库临时数组。

JSON 的 `h0`、`heff` 和 `sectors` 均在输入根基底中，单位为 $E_h$。`energies` 和 `gap_eV` 依二阶能量升序排列，`vectors` 各列为对应的模型态系数。与逐态方法比较时用参考重叠匹配根，简并组看整体投影。`residual` 是输入 CAS 子空间残差。二阶步骤没有迭代残差。GPU 上的半正则变换、有效矩阵组装与本征求解都在设备完成，扇区、能谱及本征向量合并回传。检查输入和数值状态仍有标量同步。`times` 的密度、半正则阶段用同步墙钟，GPU 扇区用同一流的事件。首次运行可能包含编译，分项不能相加代替整程时间。另查 `backend`、`fallback`、`amplitude_tiles`、`pair` 和 `rdm_panel`。

## 直接从压缩 CSF 计算

按[研究驱动编译说明](../DEVELOPMENT.md#非收缩-mr-cisd-与-q)准备同版 CUDA BAGEL、参考驱动与可选乘法库。显式[压缩 CSF 导出](../casscf/CI.md#研究驱动显式选择压缩图)支持 2 至 16 个轨道的正偶数单重态占据。DSRG 的 GUGA 密度程序目前上限为 12 个活性轨道，仍受可用内存和 CSF 数限制。以清单中的噁唑 SA8-CAS(12,10) 为例，以下命令只取其参考部分。

```bash
mod=tools.gpu.research.dsrg
flock "$lock" python3 -B -m "$mod.driver" examples/gpu/ox/input.json "$work/ox" \
  --driver "$driver" --nfrozen 5 --scratch /dev/shm --backend cuda \
  --max-mib 10240 --repeat 4 --ozaki-library "$work/libcsfgemm.so"
```

[能量驱动](../../../tools/gpu/research/dsrg/driver.py)在未指定 `--cartesian` 时保留一份原始 AO 缓冲，关闭与此存储方式冲突的积分流水和工作区交接。先检查内存盘能容纳未白化的三中心积分、度量、轨道和参考列。临时目录随驱动退出清除，结果目录仅有输入、日志与 JSON。用 `DIRECT_CSF`、`RHF_RESULT`、`CAS_THRESH` 检查参考，要求 `det_vectors=0`。重复计时共享参考和库，逐次检查有效矩阵。第一遍含建图、编译与调优开销，其余遍次分别报告。只计二阶部分时排除参考制备与读入适配器。与 XMS 对照须同时列出 SMITH 计时范围、SS-SR 的 T 后端与 MS-MR 的作用和子空间后端。

[矩形变换](../../../tools/gpu/research/dsrg/ao.py)先把一个 AO 指标投影到双占与活性列，再用参考的同一白化矩阵变换辅助指标。由密度收缩得到两组辅助电荷，乘白化矩阵的转置后直接与原始 AO 积分缩并得到库仑势。交换势只需要一侧带占据指标的因子。按预算决定原始积分是否常驻显存，放不下时从主存分块读入。省略 `--ozaki-library` 即使用原生 FP64。指定该库时，仅对选定的大矩阵乘法尝试 Ozaki II 20 模，缓存复用须通过操作数核对。检查 `products` 中的实际调用、命中、拒绝和 FP64 回退。

闭壳的库仑能对误差尤其敏感。令 $D_{\mu\nu P}$ 为原始积分，$W$ 为参考白化矩阵。先在每个 AO 行上独立求两组未白化电荷 $q_P=\sum_{\mu\nu} D_{\mu\nu P}\rho_{\mu\nu}$，然后计算 $W^T(Wq)$。单卡对这两列[同时补偿乘法和求和的舍入误差](../../../tools/gpu/research/dsrg/charge.cu)，在两次乘法之间保留低位。主机采用扩展精度。大矩阵乘法的选择保持独立。重复调用改变了可用工作区时，仍需通过相同的有效矩阵验收。

## 与 MS-MR XMS-CASPT2 共用 CSF 参考

[单点对比](../../../tools/gpu/research/dsrg/paired.py)需要启用 SMITH 的同版 CUDA 参考驱动、CuPy 和 SciPy。先评估 MS-MR 的主存和显存需求，另为内存盘留出原始 AO 积分及临时归档空间。每次选一个常规输入和新的结果目录。使用已编译的[共享 GUGA 图](../../../tools/gpu/research/nevpt2/invariant/csf/graph.py)可避免首次 DSRG 计时包含现场编译。以下命令在仓库根目录执行，`$work` 指向本次实验的绝对路径。

```bash
c++ -std=c++17 -O3 -shared -fPIC -I. tools/gpu/research/nevpt2/invariant/csf/graph.cc -o "$work/graph.so"
export BAGEL_GUGA_LIBRARY="$work/graph.so"
flock "$lock" python3 -B -m tools.gpu.research.dsrg.paired fulvene "$work/paired" \
  --driver "$driver" --scratch /dev/shm --max-mib 10240 --repeat 2
```

一次 `prepare` 产生两份临时数据。DSRG 读 AO 积分、轨道与 CSF 列，XMS 从同一参考的归档重启，读回的各根能量与 AO 导出逐项核对。沿用标准冻结轨道、等权参考与收敛门限。二阶步骤均为 FP64，DSRG 的 $s=0.5\ E_h^{-2}$，XMS 采用标准虚移。另记参考制备、DSRG 导入和 XMS 重启进程总时间。两法的二阶计时都在准备好参考后开始，到算出最终谱并同步设备为止，XMS 包含 SMITH 构造、振幅及原方程核验。`--repeat` 只重复 DSRG，`comparison.json` 的时间比用两边的第一次计算。复用取 `dsrg_result.json` 中 `samples` 的后续各次。

`dsrg_result.json` 和 `xms_result.json` 保留全部态能与模型空间旋转。设两法按能量升序排列的系数列分别为 $U$ 和 $V$，`comparison.json` 记录逐元素平方的 $(U^T V)_{ij}^2$。行是 DSRG，列是 XMS。`matched_xms` 使分配到的权重之和最大，根从 0 计。`ranked_delta_eV` 比较同能量次序的跃迁，`matched_delta_eV` 比较初态和末态均按分配对应的跃迁，均为 DSRG 减 XMS。该权重仅刻画参考子空间中的混合，未包含外部一阶波函数。近简并组应另看[子空间投影](../caspt2/FLOW.md#比较两种内收缩的能量)。跨方法差值不作数值误差或精度排名。

## 从文献方程到程序

记 $i,j$ 为未冻结双占或活性轨道，$a,b$ 为活性或虚轨道，$u,v$ 限活性。排除全活性振幅。[求解器](../../../tools/gpu/research/dsrg/solver.py)将冻结轨道计入闭壳平均场与常数。以等权一阶密度构造 Fock，分别对角化相关双占、活性和虚轨道块，同时旋转活性密度。[Park 预印本](https://arxiv.org/pdf/2111.07253#page=6)式 (11)、(15)–(19)、(22) 与 [Li 等人的式 (14)–(18)](https://arxiv.org/pdf/1603.00561#page=3)给出下列量。

$$ \Delta_{i}^{a}=\epsilon_i-\epsilon_a,\quad \Delta_{ij}^{ab}=\Delta_i^a+\Delta_j^b,\qquad r_s(d)=-\operatorname{expm1}(-sd^2)/d,\quad r_s(0)=0. $$

$$ T_{ij}^{ab}=(ai|bj)r_s(\Delta_{ij}^{ab}),\qquad U_{ij}^{ab}=2T_{ij}^{ab}-T_{ij}^{ba}. $$

$$ f^{\rm eff}_{ia}=f_{ia}+\tfrac12\sum_{uv}\gamma_{uv}(\epsilon_v-\epsilon_u)U_{iu}^{av},\qquad t_i^a=f^{\rm eff}_{ia}r_s(\Delta_i^a). $$

$$ \widetilde f_{ia}=f_{ia}+f^{\rm eff}_{ia}\exp[-s(\Delta_i^a)^2],\qquad \widetilde V_{ij}^{ab}=(ai|bj)\{1+\exp[-s(\Delta_{ij}^{ab})^2]\}. $$

Park 预印本式 (20) 把指数前的因子写成 $t_i^a$。程序采用同文式 (22)、(26) 与 Li 等式 (17) 的 $f^{\rm eff}_{ia}$。另用 $2H+[F^{(0)},T]$ 独立检查，绕开该修正单电子积分。

[生成器](../../../tools/gpu/research/dsrg/codegen.py)处理普通真空正规序的自旋标量激发串。对 $T$ 和 $\widetilde H^{(1)}$，分别从单激发系数中扣除双激发系数 $X$ 的活性旁观线收缩 $\tfrac12\sum_{uv}\gamma_{uv}(2X_{iu}^{av}-X_{iu}^{va})$。以 $P$ 表示全部 CAS，$Q_b$ 为八个外部占据扇区之一，生成

$$ W_b=P\widetilde H^{(1)}Q_b T^{(1)} P,\qquad \Delta H_b=\tfrac12(W_b+W_b^\dagger). $$

在 CAS 上反激发湮灭参考，故上式来自 [Park 式 (18)、(44)–(45)](https://arxiv.org/pdf/2111.07253#page=12) 的投影。每条线按空穴、粒子顺序保存。生成器按费米反对易关系消去全占及空的外部线，合并自旋标号，闭合自旋环给出因子 2。剩余活性串按一至三体激发算符排列。运行时与命令行打印共用同一组收缩式。`solve(..., optimize=False)` 直接执行生成的 einsum，默认生成两张量的矩阵乘法和轴置换。

### 三体项和存储

[密度程序](../../../tools/gpu/research/dsrg/density.py)通过 GUGA 的 $E_{pq}$ 作用分批构造一、二阶跃迁密度与等权三阶密度。遵循[自旋无关的系综正规序](https://arxiv.org/abs/2106.07097)及 [Park 式 (46)–(50)](https://arxiv.org/pdf/2111.07253#page=12)，在投影前只舍弃正规序的剩余三体算符。保留原始三体项的平均标量与向一、二体项的全部收缩。对每个根对，$\delta\gamma$、$\delta\Gamma_2$ 定义为跃迁密度减去乘以根重叠的等权密度。令 $A(\gamma,\gamma)_{pqrs}=\gamma_{pq}\gamma_{rs}-\gamma_{ps}\gamma_{rq}/2$，则三体项的跃迁贡献为

$$ \bar\Gamma_3\delta_{IJ}+\sum_{\rm 9\ pairs}c_{ij}\left[\bar\gamma\,(\delta\Gamma_2-\delta A)+\bar\Gamma_2\,\delta\gamma\right]. $$

此处 $\delta A$ 对两个密度因子分别变分。同一自旋线 $c_{ii}=1$，交叉线 $c_{ij}=-1/2$。程序把九种置换合成一次求和，再由两次矩阵收缩得到低阶系数。仅诊断选项 `three_body="full"` 保留未截断的二阶对易子及全部三阶跃迁密度。这个选项不执行完整 CAS 松弛。

对于两个闭壳空穴和两个虚粒子，$(1+e^{-sd^2})(1-e^{-sd^2})=1-e^{-2sd^2}$，可直接复用[闭壳对的 DF 分块与融合归约](../../../tools/gpu/research/common/df.py)，仅在此扇区传入 $2s$。其余扇区超出预算时，选取在每个激发串中只出现一次的同一外部标号切块。缺少安全切分方向或一个最小块也放不下时拒绝当前后端。没有磁盘迭代或点群筛选。

等权三阶密度的三个指标对可交换，实数平均还允许同时反转三对。以排序最小的一对作中间生成元，另外两对只需取对应后缀。先在规范代表上扣除低阶交换项，再恢复三阶密度的完整排列。对较长的 CSF 和根合并维度，按预算分段完成批量矩阵乘法并用 FP64 合并部分积。短维度保留直接乘法。原始有序路径可用 `optimize=False` 检查。

[外部收缩](../../../tools/gpu/research/dsrg/external.py)在一遍中计算两种阻尼系数及振幅。对 1h2p、2h1p 和 0h2p，按外部指标重排后合并交换收缩。2h2p 只算上三角面板对，非对角面板的交换项和权重仍完整保留。

## 核验范围

[独立对照](../../../tools/gpu/research/dsrg/_oracle.py)在至多六个空间轨道的完整单重态图上，直接构造 $H,F^{(0)},T$ 作用和对易子。以三阶密度累积量的复步方向导数检验舍弃项。两条路径共用底层 GUGA 生成元。[物理测试](../../../tools/gpu/research/dsrg/test_oracle.py)覆盖八个扇区、冻结核、非零三体项、闭壳对解析值、零分母、轨道及模型根旋转。[执行测试](../../../tools/gpu/research/dsrg/test_solver.py)覆盖逐式与优化实现、切块、容量拒绝、后端回退和 CLI。另有[密度](../../../tools/gpu/research/dsrg/test_density.py)和[AO 变换](../../../tools/gpu/research/dsrg/test_ao.py)测试。丁二烯与苯已核对 CPU 和单卡矩阵。常规八例均已执行单卡能量，噁唑与环氧乙烷另核对非半满直接导出和原有表路径。XMS 中有超出可用内存的组合。尚未用外部 DSRG 软件复算同一分子输入，结果待裁定。
