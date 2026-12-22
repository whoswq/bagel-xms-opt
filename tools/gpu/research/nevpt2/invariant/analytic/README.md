# 多态 Dyall 微扰的解析梯度与导数耦合

[伴随实现](adjoint/README.md)将全部坐标的联立求解改为每个独立能量导数矩阵元一次转置求解。[三阶扩展](../cubic/README.md)同时回传半参数生成元与外部相互作用。下文是二阶正向参照。

[实现](pt.py)对等权、同自旋、实轨道的 SA-CASSCF 解求导。能量取自[非收缩二阶式](../THEORY.md)或[自旋标量 Krylov 收缩](../scalar/DERIVATION.md)。导数耦合还要指定电子态如何从模型空间扩展到物理行列式空间。这里选取含一阶外部振幅、经过对称正交化的波函数。**能量的片段可加性证明不自动适用于这个归一化波函数的直积、密度或耦合。** 两个片段同时激发的振幅乘积不在一阶波函数内。

[Park 的 QD-NEVPT2 梯度与导数耦合](https://doi.org/10.1021/acs.jctc.9b00919)已经处理了态平均轨道与密度。另有[苯的 QD-PC 与 QD-SC 交叉点研究](https://doi.org/10.1016/j.cplett.2020.137219)。[Park 和 Shiozaki 的 XMS-CASPT2 推导](https://arxiv.org/abs/1701.02259)区分多态混合及波函数自身的导数。下文给出本原型对特定投影和波函数的定义。与 BAGEL 的 `nacmtype=full` 对照时，两个方法的能量和态重建均可能造成差异。

## 接口

在 `invariant` 目录下运行。默认 `order=0` 为非收缩，命名阶数表使用和能量程序相同的 `orders`。为使近似一致，显式传入相同的 `eta` 和 `s`。

```python
from analytic import pt, sa_refs

mc = sa_refs.reference("lih")
r = pt.nuclear(mc, order="balanced", eta=1.e-6, s=100.)
print(r["energies"], r["gradients"], r["nac"][0, 1])
print(r["numerator"], r["info"])
```

- 坐标单位为 bohr。`gradients` 的形状是 `(m,natom,3)`，单位为 $E_h/\mathrm{bohr}$。`nac` 为 $\langle\Psi_i|\partial_R\Psi_j\rangle$，形状是 `(m,m,natom,3)`，单位为 $\mathrm{bohr}^{-1}$。传入 `displacements=[v1,v2]` 可改算指定方向。
- `derivative` 是参考输入规范中的有效矩阵导数。`numerator` 是最终绝热态表示下的有限矩阵。默认 $|E_j-E_i|\le10^{-7}\,E_h$ 时，涉及该简并对的态梯度与该对的导数耦合置为 `NaN`。沿给定方向的简并一阶斜率须从简并块的本征值取得。
- 使用 [PySCF 响应](sacasscf.py)和 CPU 稠密线性代数，复用轨道与 CI 联立响应矩阵的分解。参考响应上限为 64 个 MO、500 个 CAS 行列式和 2,500 个联立变量。外部波函数的位串上限为 63 个 MO。`max_mib` 估计主要工作数组，不能限制 BLAS、Python 和积分库的全部内存。大活性空间的能量计时不能外推为导数成本。
- 要求完整轨道基、无冻结核、模型与未选同自旋 CAS 根隔离，并且态平均轨道驻点稳定。若补空间响应矩阵接近奇异，求解停止。没有处理不同权重、SOC、移动点电荷、截断辅助度量或复数核响应。给定参考态的能量仍可检验复酉变换。

## 从参考到微扰矩阵

### 参考响应与拟合积分

[轨道和 CI 方程](sa_response.md)选取 $C^T\dot C=0$，将模型旋转从联立方程移除。设 $A=C^T H_{\rm act}C$ 已扣除公共芯能。取固定点的半正则框架和模型本征框架，保留全部非对角导数。对角化基自身的导数无需显式求取。以 $\dot A=\dot C^TH_{\rm act}C+C^T\dot H_{\rm act}C+C^TH_{\rm act}\dot C$ 为例，输入 CI 方向须与基点的变换一起转入该框架。

密度拟合时，以 $T_{pq,Q}=(pq|Q)$、$J_{QR}=(Q|R)$、$U=J^{-1}T^T$ 表示库仑积分。由 $\dot J^{-1}=-J^{-1}\dot J J^{-1}$ 得

$$
g=TJ^{-1}T^T,\qquad \dot g=\dot T U+(\dot T U)^T-U^T\dot J U .
$$

$\dot T$ 包括两个 AO 中心、辅助中心和 MO 变换，$\dot J$ 包括两个辅助中心。程序用 Cholesky 解方程，要求以此重建的积分与参考使用的白化因子一致。将一、二阶积分及参考密度的导数代入闭壳层 Fock、芯能、各目标电子数的活性哈密顿量，以及各源项 $B=V\Phi(C)$，得到 $\dot B=\dot V\Phi(C)+V\Phi(\dot C)$。

### 收缩基及谱函数

沿用[有序外部槽](../scalar/DERIVATION.md)的记号，$Z_0=B$，$Z_{j+1}=D_0 Z_j-Z_j\bar A$。故

$$
\dot Z_{j+1}=D_0\dot Z_j-\dot Z_j\bar A+\dot D_0 Z_j-Z_j\dot{\bar A}.
$$

令 $M=[Z;\eta I]=QR$，$Q=[Y;F]$。对 $M=QR$ 微分并左乘 $I-QQ^T$。取投影空间内水平规范，得到

$$
\dot Q=(I-QQ^T)[\dot Z;0]R^{-1}.
$$

这给出相同子空间的切向量。严格三角 QR 的导数还含 $QK$，其中 $K^T=-K$。内部旋转同时作用于 $D_c,B_c,T_c$，在能量和 $YT_c$ 中抵消。固定 $\eta>0$ 使 $R$ 可逆。程序使用三角回代。写 $A_k=I_k\otimes\bar A$，则

$$
\begin{aligned}
\dot B_c &= \dot Y^TB+Y^T\dot B,\\
\dot D_c &=Y^T\dot D_0Y+F^T\dot A_k F
  +2\,\operatorname{Herm}\left(\dot Y^TD_0Y+\dot F^TA_kF\right).
\end{aligned}
$$

非收缩时直接取未投影的物理块。统一写 $T_c=-f_s(\mathcal L_c)B_c$。分母超算符微分包括活性算符、行内保留槽、自由槽及模型能量四部分。闭壳层空穴贡献 $-\dot f_{\rm core}^T$，虚粒子贡献 $+\dot f_{\rm virt}$。在 $\mathcal L_c$ 的本征框架中，

$$
\dot T_{c,i}=-f_s(d_i)\dot B_{c,i}-
 \sum_j f_s^{[1]}(d_i,d_j)(\dot{\mathcal L}_c)_{ij}B_{c,j}.
$$

重合点取 $f_s^{[1]}(d,d)=f_s'(d)$，特别是 $f'_s(0)=s$。当整个块满足 $sd_i^2\ge52$ 时，指数尾部的相对导数修正低于双精度舍入量级，改用逆算符的 Sylvester 导数。两空穴两粒子类用反对称外部对的分母导数，活性旁观部分相消。最后加回一次公共芯能导数，

$$
\dot H_{\rm eff}=\dot A+\dot E_{\rm core} I+
 \sum_{\rm classes}\operatorname{Tr}_{\ell}\operatorname{Herm}
  \left(\dot B_c^T T_c+B_c^T\dot T_c\right).
$$

### 物理态、规范与简并

[行列式映射](exterior.py)按 α 串在前的费米子相位，还原模型列和八类外部振幅。对有序槽的等距嵌入 $W_{\rm ord}$，外部物理振幅为 $W_{\rm ord}^T YT_c$，切向量为 $W_{\rm ord}^T(\dot YT_c+Y\dot T_c)$。合并所有带符号排列，舍弃辅助行。两空穴两粒子类还含活性旁观 CI 的导数。令 $X$ 是模型与全部物理振幅的叠列，

$$
G=X^TX,\quad N=G^{-1/2},\quad P=XN,\quad \Psi=PV,
\quad H_{\rm eff}V=V\,\mathrm{diag}(E_i).
$$

$G\succeq I$，因此正交化没有零本征值。在 $G$ 的谱基中，$\dot N_{ij}=-\dot G_{ij}/[\sqrt{g_i g_j}(\sqrt{g_i}+\sqrt{g_j})]$。模型旋转 $X\mapsto XU$ 导致 $N\mapsto U^\dagger NU$，$V\mapsto U^\dagger V$。于是 $\Psi$ 对参考基变换不变，仍可有绝热态自身的符号或简并旋转。这个归一化包含特定的高阶项，没有假设它等于有限阻尼酉变换的精确态。

令 $\gamma_{pq}=\langle\phi_p|\dot\phi_q\rangle$，$\widehat\gamma=\sum_{pq\sigma}\gamma_{pq}a^\dagger_{p\sigma}a_{q\sigma}$。共同湮灭一个电子后，收集剩余自旋串相同的行列式，求得完整跃迁密度与轨道项。定义

$$
\begin{aligned}
\Gamma &=V^T P^T(\dot P+\widehat\gamma P)V,\\
L_{ij}&=(V^T\dot H_{\rm eff}V)_{ij}+(E_j-E_i)\Gamma_{ij}.
\end{aligned}
$$

由 $P^TP=I$ 和 $\widehat\gamma^T=-\widehat\gamma$ 有 $\Gamma^T=-\Gamma$。对本征方程微分即得非简并时 $\dot E_i=L_{ii}$，$d_{ij}=L_{ij}/(E_j-E_i)$。简并块内 $L$ 有限，自身随块基旋转而共轭。在实双态且与其余谱隔离的情形，映射 $v\mapsto (L_{00}(v)-L_{11}(v),2L_{01}(v))$ 的秩为 2 才有局部线性双锥。光滑等距映射 $P$ 把模型态的实线丛映到物理态，保持闭环符号。有限环上的非对角耦合线积分可有光滑联络修正，不能单独作为量子化相位的证明。

## 验证与对照

[直接分子行列式基准](check.json)逐类核对八个未收缩振幅和独立跃迁密度。LiH、水均算全部笛卡尔梯度与耦合，选定方向重新优化几何两侧的轨道和 CI，用完整 Slater 子式重叠做差分。步长为 0.001、0.0005 bohr。非收缩和统一三阶两条路径对四阶外推的最大梯度与耦合偏差分别为 $1.26\times10^{-10}$ 和 $2.58\times10^{-11}$，单位分别为 $E_h/\mathrm{bohr}$ 和 $\mathrm{bohr}^{-1}$。H₃ 严格简并处的双根斜率偏差不超过 $4.61\times10^{-10}\,E_h/\mathrm{bohr}$。

[H₃ 完整波函数闭环](cone.json)使用 `balanced` 和 $\eta=10^{-6}$。两条解析主斜率均为 0.314531 $E_h/\mathrm{bohr}$。半径 0.006 和 0.003 bohr 的两环各取 20 点，绕数均为 −1，两条态各自变号，耦合积分绝对值为 3.141606 和 3.141596。环外对照绕数为零、两态均不变号，积分绝对值为 $3.42\times10^{-6}$。

[乙烯三态检验](ethylene_nac.md)在扭转锥化附近用 242,460 个行列式，验证一个核位移方向。[分阶版本](ethylene_balanced.json)的 $d_{01}=-1.223113$，非收缩为 −1.223020，统一三阶为 −1.239480，单位为 $\mathrm{bohr}^{-1}$。分阶版本在中间两步长外推时，三个态能斜率与全部耦合的最大差为 $5.15\times10^{-10}$ 和 $9.81\times10^{-9}$。乙烯的跨几何重叠用一阶子式展开，有限步长存在截断误差。

### LiH 与 XMS 及全 CI

[当前 BAGEL XMS](../xms/current/README.md)与[本原型](compare_df.json)使用 LiH 1.60 Å、cc-pVDZ、同一套 JK 拟合基组和等权 SA2(2,2)。PySCF 与 BAGEL 的参考能最大差为 $7.55\times10^{-12}\,E_h$。两者各自导出积分重算本模型后的最大态能差为 $2.43\times10^{-12}\,E_h$。独立 [全 CI 控制](lih_fci.json)在 BAGEL 各位移点的四电子、19 轨道 DF 哈密顿量上取三个单重态，检查第三态隔离。全 CI 轴向梯度和耦合分别从能量与完整多电子重叠四阶外推。下表均取 H 原子沿正 $z$ 的分量，跨程序只比较耦合绝对值。

| 方法 | 能隙 / $E_h$ | 基态梯度 / ($E_h$/bohr) | 激发态梯度 / ($E_h$/bohr) | $\lvert d_{01}\rvert$ / bohr⁻¹ |
|---|---:|---:|---:|---:|
| 全 CI | 0.127454755 | −0.001873637 | −0.028519283 | 0.00442835 |
| `balanced` | 0.125627614 | −0.001957653 | −0.027690485 | 0.00820202 |
| XMS-CASPT2 | 0.123910696 | −0.001829875 | −0.027811416 | 0.01306183 |

本模型比 XMS 更接近这个点的全 CI 能隙与耦合，两个总能量与梯度则以 XMS 更接近。两者都高估了该耦合。与自身重算位移的外推相比，本原型的梯度及耦合误差低于 $10^{-11}$。XMS 的数值耦合与解析值相差约 $1.53\times10^{-7}$ bohr⁻¹，步长减半仍存在。单点不足以排序两种方法的通用精度。

[三个独立进程](time_df.json)在本机单线程上计算一次 SA2 参考、两根全部笛卡尔梯度和耦合，进程墙钟中位 595 ms，参考 197 ms，解析响应与微扰 184 ms。BAGEL XMS 独立进程为 365 ms。PySCF 的 Newton 精化与 Python 启动均有开销，不能将整程比值当成导数内核的速度比。

## 复现

从 `invariant` 目录运行。`work` 指向[本轮重编及位移计算](../xms/current/README.md)生成的 `cases` 和 `diff` 的父目录。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -B analytic/sa_check.py --output "$out/sa.json"
python -B analytic/check.py --output "$out/check.json"
python -B analytic/cone.py --output "$out/cone.json"
python -B analytic/ethylene_nac.py --balanced --output "$out/ethylene.json"
python -B analytic/compare_df.py "$work" --output "$out/df.json"
python -B analytic/lih_fci.py "$work" --output "$out/fci.json"
python -B analytic/time_df.py --output "$out/wall.json"
```
