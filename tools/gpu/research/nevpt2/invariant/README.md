# 多态 Dyall 微扰的自旋标量 Krylov 收缩

[论文 PDF](../../../../../papers/spin-scalar-dyall/spin-scalar-dyall.pdf) · [复算和源码包](../../../../../papers/spin-scalar-dyall/README.md) · [理论与适用条件](THEORY.md) · [二阶程序](accelerated.py) · [三阶与解析响应](cubic/README.md)

**二阶**在所有根共用的 Dyall 分区上收缩一阶空间。**三阶**在同一投影内加入外部行列式间的相互作用。记录中的 `balanced` 和 `second` 都表示二阶，`cubic` 表示含三阶项的总结果，`full_cubic` 为同阻尼的非收缩三阶对照。`full` 指非收缩二阶。BAGEL 的[逐态 SC-NEVPT2](../../../../../docs/gpu/nevpt2/README.md)仍沿用原有接口。

## 计算结果

| 同一参考上的比较 | 二阶 | 三阶 | XMS-CASPT2 |
|---|---:|---:|---:|
| [原七体系](cubic/results/metrics.csv) 34 个匹配点的能隙 MAE / mEh | 2.232 | 1.457 | 2.303 |
| [新增三体系](fci_set/transfer/README.md) 11 个匹配点的能隙 MAE / mEh | 6.203 | 4.668 | 6.306 |
| [乙烯七点刚性扭转](torsion/metrics.csv)的能隙 MAE / mEh | 3.781 | 2.850 | 1.976 |
| [乙烯 STO-3G 交点](torsion/ci/summary.csv)相对 FCI 的锥化角偏差 / ° | −1.411 | +0.065 | +1.251 |
| [在上述三个交点反算 FCI](torsion/ci/summary.csv)的能隙 / mEh | 4.455 | 0.206 | 3.964 |
| [乙烯 cc-pVDZ 预测交点](torsion/ccpvdz/README.md)的锥化角 / ° | 84.919 | 83.822 | 88.862 |
| [共同轨道 MR-CISD](torsion/ccpvdz/mrci/README.md)在各预测点的能隙 / eV | 0.04285 | 0.02302 | 0.28289 |
| [逐态优化 MR-CISD](torsion/ccpvdz/mrci/comparison.csv)在各预测点的能隙 / eV | 0.01185 | 0.05481 | 0.25494 |

乙烯三种预测都用等权 SA3-CAS(4,3)。刚性扫描和 STO-3G 交点采用 16 电子全 CI，后者固定键长及 H–C–H 夹角。cc-pVDZ 两套参照均支持两个 Dyall 预测角更靠近能序反转区间，对两阶之间的排序有分歧。参照同时改变轨道和组态空间。两种基组均未优化全维最低能量交点。

[逐点对照](cubic/results/points.csv)显示，原始 34 个匹配点上取消三阶收缩使能隙平均改变 0.0085 mEh，固定投影增加三阶项则平均改变 1.036 mEh。若保留模型漏态的水分子构型，原 35 点的三阶能隙 RMSE 升至 23.349 mEh，高于 XMS 的 22.076 mEh。[乙烯 90° 的 CAS(2,2) 重启检查](torsion/REFERENCE.md)也有未通过项。

## 程序与验证

| 工作 | 入口 |
|---|---|
| 运行自旋标量二阶能量 | [收缩与非收缩核验](scalar/README.md) · [CPU 与单卡后端](performance/README.md) |
| 二阶和三阶分别花多少时间 | [12 组同参考单线程计时、薄 QR 与复杂度](performance/scaling/README.md) · [三阶外部作用](cubic/README.md) |
| 核梯度、导数耦合与几何相位 | [伴随求解](analytic/adjoint/README.md) · [H₃ 分支平面](fci_set/branching/README.md) · [三阶闭环](cubic/results/loops.json) |
| 重建乙烯的计算 | [参考态与积分](torsion/REFERENCE.md) · [FCI 交点和刚性扫描](torsion/README.md) · [两套 MR-CISD](torsion/ccpvdz/mrci/README.md) |
| 核查边界和历史结果 | [旧收缩、交叉切片与复现](HISTORY.md) · [低自旋反例](audit/README.md) · [真实零分母](scalar/results/pole.json) |

## 二阶能量示例

在本目录使用 Python 3.10 或 3.11、NumPy 1.26.4、SciPy 1.11 或 1.13、PySCF 2.15.1。GPU 测试使用 CuPy 13.6.0 的 CUDA 12 版本，只暴露一张卡。以下最小示例在轻微偏离交叉点的构型上计算两个态。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from topology.h3 import casscf
import accelerated, dyall

mc = casscf(.002, .001)
r = accelerated.solve(**dyall.cas_input(mc), order='balanced', device='cpu', s=100., eta=1.e-6)
print(r['heff'])
print(r['energies'], r['energies'][1] - r['energies'][0])
print(r['residual'], r['amplitude_norm'], r['damped_fraction'])
PY
```

- [`cas_input`](dyall.py)接收已收敛的 PySCF CAS 波函数。对密度拟合的 CASSCF 读取同一套白化因子。普通分子使用 AO 双电子积分。[加速接口](accelerated.py)支持 `device='cuda'`。同一条路径固定阶数表、模型、增广参数与阻尼，另用非收缩模型核对收缩误差。
