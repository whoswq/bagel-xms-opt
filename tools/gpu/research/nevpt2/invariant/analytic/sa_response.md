# 等权 SA-CASSCF 的解析核响应

[sacasscf.py](sacasscf.py) 对轨道与 CI 驻点方程同时求导，复用一次矩阵分解求多个核位移方向。下列推导与[独立验证](sa_check.json)针对常规四指标分子积分。核位移差分只在验证程序中使用。

```python
from analytic import sacasscf

response = sacasscf.prepare(mc)
data = response.data
tangent = response.direction(v)
print(response.info)
```

在 `invariant/` 目录使用以上接口。输入 `mc` 为收敛的 PySCF 同自旋等权态平均解。$R(t)=R_0+t v$，其中核坐标以 bohr 计，`v` 形状为 `(natm,3)`。常规积分下 `data` 采用 `dyall.cas_input(mc)` 的轨道及行列式顺序。`dh`、`deri`、`dci`、`denuc` 对应原输入的方向导数。`gamma` 为完整 MO 基的反对称联络，供外部行列式重叠导数使用。

## 规范与方程

设 $U$ 为方形实 MO 系数矩阵，$\chi$ 为 AO，$A=U^T\langle\chi|\dot\chi\rangle U$。取

$$
\dot U=U(-A+\gamma),\qquad
\gamma=\langle\phi|\dot\phi\rangle=-\gamma^T.
$$

闭壳层、活性、虚轨道三个块内的 $\gamma$ 各为零。先取 $\gamma=0$，用核吸引、动能、重叠及双电子 AO 积分的解析导数和 $-A$ 项求固定规范的 $\dot h,\dot g$。再把待求的跨块旋转作用到每个积分指标上。这样保留了基函数随核运动的贡献。

$C$ 为 $m$ 个模型态组成的正交列阵，$H$ 为 CAS 哈密顿量，$M=C^T H C$。在相同 $S^2$ 和 $M_S$ 扇区中取模型补空间正交基 $Q$。选取水平规范 $\dot C=QX$，即 $C^T\dot C=0$。由 $HC=CM$ 得

$$
(Q^THQ)X-XM+Q^T\dot H C=0.
$$

这里 $\dot H$ 包括轨道响应。整个模型块保留在 $M$ 中，方程不含模型内两个根的能差倒数。严格简并时可求模型矩阵导数，单独的绝热态方向仍依赖基的选择。

等权平均的一、二阶密度 $D,\Gamma$ 含闭壳层，双电子积分采用化学家记号。令

$$
F_{pi}=\sum_j h_{pj}D_{ij}+\sum_{jkl}(pj|kl)\Gamma_{ijkl}.
$$

取跨块独立分量 $2(F-F^T)=0$，微分每个积分指标和密度矩阵，得到轨道方程。轨道与 CI 的混合块由 $Q_k$ 和 $C_j$ 的对称跃迁密度构造。将上面的 CI 方程乘 $2/m$ 后，与轨道方程合并求解。实现使用实数稠密矩阵及 LU 分解。响应矩阵近奇异时停止并要求检查模型空间或轨道，而不对根间能差加移位。

## 独立复核

[sa_refs.py](sa_refs.py) 从各自几何独立重做 SCF 和等权 CASSCF，直接对角化小型 CAS。初始一步法中，LiH 在过紧停止条件下和水在普通初猜下均遇到过未收敛。验证采用先收敛再由 [PySCF 自带 Newton 算子](https://pyscf.org/_modules/pyscf/mcscf/newton_casscf.html) 将完整驻点残差降到 10⁻¹² 以下的流程。未使用解析响应程序的矩阵来修正差分参考。

[sa_check.py](sa_check.py) 对每个体系取一个确定的随机单位方向，分别在 ±0.002 和 ±0.001 bohr 重新优化。用跨几何重叠的极分解对齐三个轨道块，变换活性行列式后再对齐整个模型空间。下表为相对四阶差分的绝对 Frobenius 偏差。$\dot h,\dot g,\dot H_{\rm model}$ 的单位为 Eh/bohr，$\dot C,\gamma$ 的单位为 bohr⁻¹。

| 体系 | 轨道 / CI 变量数 | $\dot h$ | $\dot g$ | $\dot C$ | $\gamma$ | $\dot H_{\rm model}$ |
|---|---:|---:|---:|---:|---:|---:|
| LiH SA2(2,2) | 26 / 2 | 9.60e−12 | 1.87e−11 | 1.15e−12 | 6.40e−12 | 1.26e−11 |
| 水 SA2(4,4) | 54 / 36 | 2.46e−9 | 1.03e−9 | 2.67e−10 | 3.54e−10 | 1.63e−10 |
| 乙烯 SA3(2,2) | 257 / 0 | 7.54e−10 | 1.76e−9 | 4.48e−13 | 1.37e−10 | 5.15e−10 |
| 等边 H₃ SA2(3,3) | 9 / 12 | 2.62e−11 | 5.06e−11 | 7.00e−12 | 1.18e−13 | 3.99e−12 |

乙烯取[扭转与锥化切片](../ethylene/README.md)上的 $(-0.018,-0.15)$ rad，使用 6-31G*。三根已覆盖整个 CAS 单重态空间，因此 $\dot C=0$。其余分子使用 6-31G。H₃ 为边长 2 bohr 的双重态，中心双根能隙小于 2 × 10⁻¹⁵ Eh。

所有模型态的对角导数与 PySCF 独立拉格朗日梯度的最大偏差为 1.30 × 10⁻¹¹ Eh/bohr。三个单重态体系前两根非绝热耦合分子的最大偏差为 5.61 × 10⁻¹³ Eh/bohr。PySCF 的开壳层 ROHF 耦合程序在 H₃ 的闭壳层项出现密度形状错误。该点严格简并，另取 $(C_0\pm C_1)/\sqrt{2}$ 两个等价根的解析梯度差的一半，独立复核非对角元，偏差为 4.48 × 10⁻¹⁴ Eh/bohr。

当前处理完整实轨道基、等权同自旋模型和无冻结核的常规分子。稠密保护限制为 64 个 MO、500 个 CAS 行列式、2500 个响应变量。未覆盖不同权重、复数波函数、截断轨道或模型与未选根失去隔离的情况。本文数值只验证参考响应，完整微扰波函数的[乙烯测试](ethylene_nac.md)单列。

在本目录复现，环境版本保存在 JSON 中。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B sa_check.py --output /tmp/sa_check.json
```
