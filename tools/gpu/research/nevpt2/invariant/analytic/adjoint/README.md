# 自旋标量 Dyall 微扰的伴随梯度与导数耦合

[伴随程序](__init__.py)复用[原正向程序](../README.md)中的参考、投影和一阶物理波函数。一个实对称目标矩阵只需一次外部振幅的反向传播和一次轨道与 CI 联立转置求解，即可得到全部笛卡尔分量。对 $m$ 个根同时求所有梯度和两两耦合，共需 $m(m+1)/2$ 个右端。原程序需要 $3N_{\rm atom}$ 个核位移方向。如果只关心一个位移方向，仍可用原程序。

## 接口

在 `invariant/` 目录运行。输入是已收敛的同自旋等权 SA-CASSCF。这里明确指定与[分阶能量](../../scalar/README.md)相同的三个参数。省略阶数时沿用正向程序的非收缩默认值。

```python
from analytic import adjoint, sa_refs

mc = sa_refs.reference('water')
obj = adjoint.Adjoint(mc, order='balanced', eta=1.e-6, s=100.)
gap_gradient, diagnostics = obj.weighted([[-1., 0.], [0., 1.]])
r = obj.all()
print(r['gradients'], r['numerator'][0, 1], r['nac'][0, 1])
```

- `adjoint.nuclear(mc, **options)` 与构造对象再调用 `all()` 等价。`gradients` 形状为 `(m,natom,3)`，`numerator` 和 `nac` 为 `(m,m,natom,3)`。能量用 $E_h$，核坐标用 bohr。
- 已有 `resp = sacasscf.prepare(mc)` 和 `surf = pt.Surface(resp.data, **options)` 时，可以调用 `adjoint.Adjoint.from_surface(resp, surf)`。传入的积分、CI 及框架须相同。不要原位修改参考数据。
- `obj.weighted(L)` 返回 $\sum_{ij}L_{ij}N_{ij}$ 和这次 Z 向量的真残差等诊断。$N_{ii}$ 是孤立态梯度，$N_{ij}$ 是未除能隙的耦合分子。选一个非对角元可令 $L_{ij}=1$，其余为零。程序取 $L$ 的对称部分。
- `obj.all(min_gap=1.e-7)` 在 $|E_j-E_i|\le\texttt{min\_gap}$ 时将受影响的态梯度和该对 NAC 置为 `NaN`。绝热态相位影响耦合的符号。简并块内的 $N$ 随基变换，沿位移的斜率取投影到该方向的简并块本征值。

## 伴随方程

沿用[正向推导](../README.md)及[收缩定义](../../scalar/DERIVATION.md)。下文 $\langle X,Y\rangle=\operatorname{tr}(X^T Y)$，$\bar X$ 表示目标对 $dX$ 的系数。这里 $L$ 是中心点的实对称权重，$H_{\rm eff} V=V E$，$\Delta_{ij}=E_j-E_i$。固定 $L,V,E$ 来收集线性微分的系数。

$$ \langle L,N\rangle=\langle W,dH_{\rm eff}\rangle+\langle A,P^T dP\rangle+\langle L\circ\Delta,\Gamma_{\rm orb}\rangle,\qquad W=V L V^T,\quad A=V(L\circ\Delta)V^T. $$

其中 $P$ 为归一化物理态框架，$\Gamma_{\rm orb}$ 为绝热基中的轨道联络。该式表示一个微分的线性组合，不要求 NAC 是某个标量势的梯度。

### 物理态与联络

[物理态回传](density.py)从 $P=XR$ 出发，$X$ 堆叠参考与一阶外部行列式系数，$G=X^TX$，$R=G^{-1/2}$。令 $D_R$ 为 $G\mapsto G^{-1/2}$ 的 Fréchet 导数。在 $G$ 的本征基中，它逐元乘以 $-1/[\sqrt{g_i g_j}(\sqrt{g_i}+\sqrt{g_j})]$，在实对称矩阵上自伴随。由 $P^TdP=RX^T dX R+RGdR$ 得

$$ \bar X=X\left[R A R+2D_R\!\left(\operatorname{sym}(GR A)\right)\right]. $$

轨道联络的伴随由 $L\circ\Delta$ 与完整物理态的反对称跃迁密度收缩得到。$\bar X$ 先恢复行列式相位，再按归一化后的有序槽排列送回各自旋字。对等自旋双空穴或双粒子保留交换负号。2h2p 的活性旁观根也对 $dC$ 有贡献。

### 谱核与增广投影

[外部类的反向传播](contraction.py)同时处理能量与物理振幅。以下省略有序槽的重排。设 $T=-f_s(\mathcal L)B$，$f_s(x)=(1-e^{-s x^2})/x$，且 $f_s(0)=0$。除物理回传给出的 $\bar T_{\rm phys}$ 外，$\operatorname{sym}(B^TT)$ 还贡献 $B W$。在 $\mathcal L$ 的本征框架中写成

$$ U=-(\bar T_{\rm phys}+BW),\qquad \bar B=TW+f_s(\mathcal L)U,\qquad \bar{\mathcal L}_{ab}=\operatorname{sym}_{ab}\left[U_a f_s^{[1]}(x_a,x_b) B_b\right]. $$

按相同的旁观指标求和即可得到活性算符、自由和保留外部槽、模型能量的伴随。右乘模型能量带负号。程序只取相应部分迹。重合节点取导数，$f'_s(0)=s$。若固定旁观指标后整条谱都满足 $sx^2\ge52$，则在双精度下可用 $-f_s(x)f_s(y)$ 分解两点差商。其余部分分片计算稳定差商，不显式形成超算符矩阵。

对自旋标量投影，记 $[Z;\eta I]=Q R_q$，$Q=[Y;F]$。先从物理振幅 $YT_c$、投影源 $Y^TB$ 和投影分母 $Y^TD_0Y+F^TA_k F$ 得到 $\bar Q$。$A_k$ 是按阶数与自由空间槽重复的模型能量，故还须对 $F\bar D_c F^T$ 取这两个指标的部分迹。对水平规范 QR 微分转置得到

$$ \bar Z=\left[(I-QQ^T)\bar Q\right]_{\rm phys} R_q^{-T}. $$

用三角方程求解，固定 $\eta>0$。反向遍历 $Z_{j+1}=D_0 Z_j-Z_j A_0$，$A_0$ 只按自由槽重复模型能量。每一步累加

$$ \bar Z_j\mathrel{+}=D_0\bar Z_{j+1}-\bar Z_{j+1}A_0,\qquad \bar D_0\mathrel{+}=\bar Z_{j+1} Z_j^T,\qquad \bar A_0\mathrel{-}=Z_j^T\bar Z_{j+1}. $$

$\bar D_0$ 也只计算所需的活性和外部部分迹。将各自旋扇区的活性哈密顿量伴随转回积分时只用一、二阶跃迁密度。源项按原创建湮灭算符表与积分索引逆向累加。共同 Fock 矩阵的态平均活性密度对 CI 的响应包含在内。

### SA-CASSCF 的 Z 向量

将[正向参考方程](../sa_response.md)写为 $M y=-b$。$y$ 由跨空间轨道旋转和同自旋模型补空间中的 CI 系数组成。前两步给出对一、二电子 MO 积分 $h,g$，CI 列 $C$，核排斥能及轨道联络的伴随。对于对称化后的积分伴随，旋转的系数为

$$ K=\bar\gamma+2h\bar h+4g_{(1)}\bar g_{(1)}^T. $$

下标 $(1)$ 表示将第一个轨道指标放在行，其余指标放在列。取 $K-K^T$ 的独立跨块元素，与 $Q_{\rm CAS}^T\bar C$ 一起组成 $\bar y$。$Q_{\rm CAS}$ 是未选同自旋 CAS 根的正交基。于是

$$ M^T z=\bar y,\qquad \langle L,N\rangle=\left.\langle L,N\rangle\right|_{y=0}-z^T b. $$

[转置求解与 AO 收缩](__init__.py)复用同一个 LU 分解，检查 $\|M^T z-\bar y\|_2$。将 $-z^T b$ 合入松弛密度后，直接收缩所有原子的核排斥、核吸引、重叠及双电子 AO 导数。拟合积分 $g=T J^{-1}T^T$ 取 $U=J^{-1}T^T$，$\bar T=2\bar g U^T$，$\bar J=-U\bar g U^T$，包括辅助中心的导数。

### 附加修正

`adjoint.pullback(surf, L)` 可单独返回与 `surf.direction` 五个输入同序的伴随字典。若修正 $H_{\rm eff}$ 且沿用同一物理框架 $P$，先更新 `surf.heff`、`energies`、`v`、`states`，置 `rho=None`。给 `pullback`、`weighted` 或 `all` 传入 `extra=callback`。回调 `callback(surf, W)` 只返回附加项 $\langle W,dK\rangle$ 的系数。可选 `x` 对应未归一化物理波函数，`f`、`fc` 对应半正则框架中的共同与闭壳 Fock，`dh`、`deri`、`dci`、`denuc`、`gamma` 对应原输入框架。修改归一化、投影或物理波函数定义时需要重新推导相应部分。

## 数值核验

[逐项结果](results.json)由[验证程序](check.py)生成。固定 $s=100\ E_h^{-2}$，$\eta=10^{-6}$ 和 `balanced`。常规积分沿用[参考几何与收敛条件](../sa_refs.py)，拟合 LiH 用[原有 cc-pVDZ 和 def2-universal-jkfit](../compare_df.py)。乙烯沿用扭转锥化的 $(-0.018,-0.15)$ rad 点。检查每个原子的完整三维向量，不重复计入对称或反对称的另一半。

| 体系 | 参考和基组 | 正向核方向 | 伴随右端 | 重优化差分斜率误差 | 重优化差分 NAC 误差 |
|---|---|---:|---:|---:|---:|
| LiH | SA2(2,2) 6-31G | 6 | 3 | 2.47e−12 | 1.62e−14 |
| 水 | SA2(4,4) 6-31G | 9 | 3 | 1.23e−10 | 2.58e−11 |
| 等边 H₃ | SA2(3,3) 6-31G | 9 | 3 | 5.79e−12 | 简并 |
| DF LiH | SA2(2,2) cc-pVDZ | 6 | 3 | 9.72e−12 | 4.36e−12 |
| 乙烯 | SA3(2,2) 6-31G* | 18 | 6 | 本轮未做 | 本轮未做 |

**固定输入。** 11 个态能和 7 个能隙对照[矩算法及其同阶回退](../../scalar/krylov.py)，最大绝对误差分别为 5.69e−14、9.95e−14 $E_h$。导数对照同一个 `Surface` 的正向解析解，32 个梯度、25 个非对角耦合分子、25 个 NAC 和 9 个简并块向量全部通过，1 个乙烯梯度使用绝对门限。最大偏差分别为 3.97e−14、7.99e−15、3.33e−12 和 7.14e−16。乙烯最低两根的能隙约为 0.001846 $E_h$，相应各原子 NAC 范数在 11.5 至 26.9 bohr⁻¹，最大 NAC 偏差占[允许门限](../../../../../../../docs/gpu/VALIDATION.md)的 24.8%。四个双根输入另检验随机加权和旋转后加权共 20 个向量，全部通过，无绝对门限回退。首轮与补入扩展测试后的重跑仅乙烯末位有差异，首轮没有绝对门限回退。

**收敛和边界。** 五个中心点采用独立 Newton 精化，轨道驻点残差最大 2.76e−13，CAS 子空间残差最大 7.10e−15，18 个直接转置求解的最大真残差为 3.42e−16。两路复用同一参考，未逐步对照未收敛轨迹。等边 H₃ 双根能隙低于 2e−15 $E_h$，检查了简并保护。合成开壳模型在 $s=0.2$ 对非收缩、`balanced` 和 `extended` 检查任意物理振幅及积分种子与正向微分的内积，覆盖全部八类。还检验了错误数据、复数或非有限权重等七个拒绝分支。

**独立位移。** 表中最后两列是所选单位方向的最大绝对误差，单位分别为 $E_h/\mathrm{bohr}$、$\mathrm{bohr}^{-1}$。正负位移后重新优化轨道和 CI，用 0.001 与 0.0005 bohr 中心差分作四阶外推。非简并点用[完整行列式子式重叠](../exterior.py)对齐相位，H₃ 取简并块本征斜率。差分用 1e−8 的独立诊断标准。乙烯本轮检查全部解析分量，旧的重优化验证只测了[一个方向](../ethylene_nac.md)。

[H₂ 的真实共振点](../../proof/h2.py)另用 CP-RHF 的键轴响应。物理分母 6.33e−15 $E_h$，耦合 35.04 m$E_h$。非收缩及分阶的 3×3 分子矩阵对正向误差均小于 7.42e−16 $E_h/\mathrm{bohr}$。以 0.00025 和 0.000125 bohr 位移外推后，两种方法的斜率和 NAC 最大偏差为 1.10e−10 与 1.62e−11。这只验证有限阻尼模型的解析导数。未扩展模型在该点的[第三态能量误差](../../scalar/README.md)仍有约 185 m$E_h$。

## 耗时与复现

[计时](timing.py)在 Intel Core i7-13700K 的逻辑核 8 上单线程交替运行，每路三个新进程，表中是中位秒数。[每次记录](timing.json)中，响应包括准备积分、参考响应矩阵与分解、微扰能量、物理态构造及全梯度和全部两两 NAC。进程时间还包括启动、导入库、参考态计算、序列化与退出。

| 体系 | 正向响应 | 伴随响应 | 正向进程 | 伴随进程 |
|---|---:|---:|---:|---:|
| DF LiH | 0.180 | 0.090 | 0.592 | 0.486 |
| 水 | 0.302 | 0.177 | 0.856 | 0.738 |
| 乙烯 | 8.870 | 2.640 | 9.816 | 3.580 |

18 个进程的 21 个态能、15 个能隙、84 个梯度、69 个耦合分子和 69 个 NAC 配对均通过，两个乙烯梯度依靠绝对门限。以上性能只覆盖同一 Python 原型的两种微分方向。程序仍构造稠密活性矩阵、完整物理行列式系数和四指标积分。沿用实正交完整轨道、无冻结核、等权同自旋、参考隔离和工作区检查。上限为 63 个 MO、500 个 CAS 行列式和 2,500 个联立变量。`max_mib` 仅估算主要工作数组，尚未测量含库缓存的峰值内存。没有迁移至 GPU 或 BAGEL 的生产入口。

在 `invariant/` 下运行。环境为 Python 3.11.7、NumPy 1.26.4、SciPy 1.11.4、PySCF 2.15.1。输出文件须尚不存在。快速检查可给第一条 Python 命令加 `--quick` 跳过乙烯。计时选择本机允许的空闲核。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -B -m analytic.adjoint.check --output "$out/results.json"
taskset -c 8 python -B -m analytic.adjoint.timing --repeat 3 --output "$out/timing.json"
```
