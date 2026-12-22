# LiH 和 H₄ 的解析导数与 FCI 位移对照

**十个非简并几何上，`balanced` 的导数耦合绝对值有八次更接近 FCI。两态梯度的合并平均绝对误差接近，XMS 在 20 个梯度分量中有 13 个更接近 FCI。** 每个几何只比较一个笛卡尔方向，统一选输入中最后一个氢原子的 $z$ 坐标。LiH 的这一方向等同于固定 Li 后拉长键，H₄ 的这一方向只移动末端氢，与[几何扫描](../README.md)中同时改变多个核坐标的方向不同。

## 误差统计

表中每格左侧为 `balanced`，右侧为 XMS-CASPT2。能量梯度按 $E_h/\mathrm{bohr}$ 计，导数耦合按 $\mathrm{bohr}^{-1}$ 计。梯度保留符号，导数耦合比较绝对值，因为两根电子态的相对相位任意。对每个目标求相对 FCI 的平均绝对误差。完整结果见[逐点数据](points.csv)和[汇总表](metrics.csv)。

| 目标 | LiH 五点 | H₄ 五点 | 合并十点 | 误差较小的点数 |
|---|---:|---:|---:|---:|
| S₀ 梯度 | 0.001315 / 0.001633 | 0.001938 / 0.001905 | 0.001627 / 0.001769 | 4 / 6 |
| S₁ 梯度 | 0.001757 / 0.002194 | 0.000940 / 0.000205 | 0.001349 / 0.001200 | 3 / 7 |
| 能隙梯度 | 0.001716 / 0.002789 | 0.002878 / 0.002001 | 0.002297 / 0.002395 | 1 / 9 |
| 耦合绝对值 | 0.015276 / 0.030742 | 0.019980 / 0.021855 | 0.017628 / 0.026298 | 8 / 2 |

合并两个态的 20 个梯度分量后，MAE 为 0.001488 和 0.001484 $E_h/\mathrm{bohr}$。能隙梯度的平均值受到一个点的强烈影响。LiH 在 3.2 Å 时，`balanced` 和 XMS 对能隙梯度的偏差分别为 +0.004542 和 +0.010444 $E_h/\mathrm{bohr}$。其余九个点均为 XMS 的能隙梯度偏差较小。

LiH 的五个点中，`balanced` 的耦合绝对值全部更接近 FCI。3.2 Å 时，FCI、`balanced` 和 XMS 的耦合绝对值分别为 0.180259、0.234092 和 0.257042 $\mathrm{bohr}^{-1}$。H₄ 的两种方法在全部点都低估了耦合绝对值。这里没有测试接近零能隙的极限、完整耦合矢量或沿动力学轨迹的相位跟踪。

## 数值定义与核验

[LiH 原始记录](raw.json)和 [H₄ 原始记录](h4.json)采用 [35 点能量表](../raw.json)中的十个中心几何，各有四个独立位移点。两体系均用 cc-pVDZ 和等权 SA2-CASSCF(2,2)。LiH 采用 SVP-JKFIT，H₄ 采用 cc-pVDZ-JKFIT。每个中心和位移点重新求解相同物理输入的 BAGEL RHF 和 CASSCF，导出同一套 MO 积分给全电子 FCI，并从归档计算跨几何 MO 重叠。原始记录中的 `bohr` 表示最后一个氢原子的 $z$ 坐标。坐标换算按 BAGEL 采用 $1\ \mathrm{bohr}=0.52917721067$ Å。

FCI 用 PySCF 求三个最低单重态。以 $S(q)$ 表示中心和位移 $q$ 处 MO 的重叠矩阵。两体系都有两个 α 电子和两个 β 电子。按同一行列式顺序构造单个自旋的子式矩阵 $M_{IJ}(q)=\det S_{I,J}(q)$。若 $C_i$ 是第 $i$ 个 FCI 根的 α 和 β 串系数矩阵，跨几何电子态重叠为

$$ L_{ij}(q)=\mathrm{tr}\big[C_i(0)^\dagger M(q) C_j(q) M(q)^T\big]. $$

每个实态按中心态重叠的符号调整相位。取 $\delta_h f=[f(h)-f(-h)]/(2h)$，能量梯度用 $\delta_h E_i$，导数耦合用 $\delta_h(L_{01}-L_{10})/2$。步长为 0.001 和 0.0005 bohr，两次中心差分按 $(4D_{h/2}-D_h)/3$ 外推。所有 50 个几何的两自旋哈密顿量残差最大为 $8.70\times10^{-12}\,E_h$ 以下，最大 $|\langle S^2\rangle|$ 低于 $5.62\times10^{-23}$，最小 S₁−S₀ 和 S₂−S₁ 能隙分别超过 0.052 和 0.032 $E_h$。中心与位移的 FCI 态对角重叠绝对值均大于 0.9999996。外推值与小步长结果的最大差为梯度 $3.47\times10^{-8}$ 和耦合 $2.21\times10^{-8}$ 以下。该差值用于估算步长敏感性。

`balanced` 使用[含一阶外部振幅且经对称正交化的波函数](../../analytic/README.md)，$s=100\,E_h^{-2}$，$\eta=10^{-6}$。解析导数基于独立的 PySCF DF 轨道与 CI 响应，包含辅助中心和度量项。FCI 比较采用 BAGEL 导出的积分。为核验两种实现，分别对 BAGEL 导出的波函数和 PySCF 重新优化的波函数做位移差分。两个程序使用相同拟合基组，LiH 在 PySCF 中使用 `def2-universal-jkfit`。50 个几何上两套 CAS 和微扰谱的最大差分别低于 $4.10\times10^{-10}$ 和 $1.59\times10^{-10}\,E_h$。

XMS 采用 SS-SR、0.2 $E_h$ 虚位移、`nacmtype=full` 和 `ciderivative=true`。每个中心计算两个态的解析梯度和两个顺序的耦合。40 个 Z 方程的轨道与缩放 CI 残差分别低于 $5.67\times10^{-11}$ 和 $6.95\times10^{-11}$。另由 BAGEL 数值 NAC 驱动独立验证全部坐标。用于比较的耦合定义依赖相应方法的态重建，结果同时反映有效哈密顿量和波函数近似。

| 解析值与自身两步外推的最大差 | 梯度 / ($E_h$/bohr) | 耦合 / bohr⁻¹ |
|---|---:|---:|
| `balanced`，PySCF 重优化 | 1.04×10⁻¹⁰ | 4.72×10⁻¹¹ |
| `balanced`，BAGEL 归档重算 | 1.52×10⁻⁸ | 3.97×10⁻⁷ |
| XMS，BAGEL 独立位移 | 2.69×10⁻⁷ | 9.22×10⁻⁶ |

XMS 两步外推没有消除残差。上表保留最大差值和[原始有符号分量](h4.json)，未将位移核对视为固定输入 CPU 与 GPU 算子的验收。

## 复算

[统计程序](report.py)仅依赖 NumPy，重新计算能量差分、相位对齐后的重叠差分及全部误差统计。在 `invariant` 目录执行。

```sh
out=$(mktemp -d)
python -B fci_set/derivatives/report.py --out "$out/tables"
```

若重跑电子结构，先按[主表步骤](../README.md)生成 `work`、`out/cases` 和 `out/raw.json`。正式代码的 `src` 需与 CPU 构建一致。第一步运行 [BAGEL 驱动](bagel_scan.py)，第二步运行 [FCI 和解析响应](evaluate.py)。每次复算使用独立工作目录。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BAGEL_NUM_THREADS=1
for species in LiH H4
do
  python -B fci_set/derivatives/bagel_scan.py --species "$species" --workers 3 \
    --build "$work" --cases "$out/cases" --out "$out/diff-$species"
  python -B fci_set/derivatives/evaluate.py --species "$species" --workers 3 \
    --cases "$out/cases" --diff "$out/diff-$species" --raw "$out/raw.json" --out "$out/$species.json"
done
python -B fci_set/derivatives/report.py --inputs "$out/raw.json" \
  --lih "$out/LiH.json" --h4 "$out/H4.json" --out "$out/recomputed-derivatives"
```
