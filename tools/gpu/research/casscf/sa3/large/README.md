# TPE 两态和三态平均十轨道解的局部稳定性

对 [83、113 号轨道扩展的 SA3-CAS(10,10)](../gpu/README.md) 重解 CI 并检查全部 64,535 个非冗余轨道旋转。**最低收敛 Ritz 值为 +0.00710219 Eh/rad²**，正负两侧沿这个模式重新优化 CI，能量都上升。没有检出鞍点所需的负曲率。有限次子空间搜索无法证明完整 Hessian 正定，结论只适用于这组轨道附近、固定构型和给定的等权三态能量。

## 三个收敛终点

三组均从相应 GPU 终点重解五根，在同一积分和旋转坐标约定下计入 CI 响应。下表给出沿最低模的固定和松弛 CI 曲率，以及沿同一方向做两档正负位移所得的松弛中心差分。曲率单位为 Eh/rad²，步长单位为 rad。

| 平均态与增补轨道 | 梯度 RMS | 最低模残差 | 固定 CI | 松弛 CI | $h=0.010$ | $h=0.005$ |
|---|---:|---:|---:|---:|---:|---:|
| [SA2，83、113](sa2expanded-refined.json) | 9.597×10⁻⁹ | 5.08×10⁻⁸ | 0.04095083 | 0.00390979 | 0.00391169 | 0.00391063 |
| [SA3，83、113](refined.json) | 9.150×10⁻⁹ | 7.31×10⁻⁸ | 0.04627403 | 0.00710219 | 0.00710603 | 0.00710379 |
| [SA3，81、113，重启后](continued-refined.json) | 8.886×10⁻⁹ | 7.63×10⁻⁸ | 0.04941272 | 0.00864075 | 0.00864455 | 0.00864199 |

三组的正负两侧平均能量均升高。详见 [SA2](sa2expanded-checked.json)、[主方案 SA3](checked.json)和[备选重启 SA3](continued-checked.json)的位移数据。备选空间首次计算在 300 步触及上限，其[第 180 步的负曲率](alternate.md)属于梯度尚未收敛的中间点。重启保留最后求值的双占据和活性轨道，更换虚轨道框架，读取公共积分，重新初始化 CI 和信赖域。

## 主方案 SA3 的模型与重解

诊断使用 Intel Xeon Silver 4310 的 8 个物理核、FP64 以及 [CPU D 的补偿谱白化积分](../../abcd/README.md)。GPU 最终轨道固定，重新构造 CI Hamiltonian。用 19,404 个单重态 CSF 求最低五根，检查残差、存档 CI 向量的投影以及与原能量的差值。前三根重解前后的最大绝对差为 $3.87\times10^{-12}$ Eh，五根的最大残差为 $5.21\times10^{-14}$。这项检查只验证给定轨道上的结果。

| 项目 | 数值 |
|---|---:|
| 双占据 / 活性 / 虚轨道 | 83 / 10 / 685 |
| $S_1-S_0$ / Eh | 0.214090744977 |
| $S_2-S_1$ / Eh | 0.000767411512 |
| $S_3-S_2$ / Eh | 0.064624341353 |
| 重解后轨道梯度 RMS | 9.150×10⁻⁹ |
| 只允许涉及活性轨道的 7,680 个旋转时的最低值 / Eh·rad⁻² | 0.0076274281 |
| 全空间搜索次数 / 本征残差 | 29 / 7.31×10⁻⁸ |
| 最低模上的固定 CI 曲率 / Eh·rad⁻² | 0.0462740340 |
| 最低模上的松弛 CI 曲率 / Eh·rad⁻² | 0.0071021921 |

## 等权平均的 CI 响应

设 CI Hamiltonian 为 $H$，本征对为 $(E_i,c_i)$，轨道积分参数为 $x_\alpha$。令 $P=\sum_{i=0}^{2}c_i c_i^\mathsf T$、$Q=I-P$，将 $Q(\partial H/\partial x_\alpha)c_i$ 按列排成 $B_i$。等权平均对三态子空间内的任意正交变换不变，因此平均能量的二阶响应中，三态相互耦合的成对项抵消。只需要平均空间以外的 CI 响应。令 $J$ 为积分参数对非冗余轨道旋转的导数，则

$$ H_{\rm relaxed}=H_{\rm fixed}-J^\mathsf T R J,\qquad R=\frac{2}{3}\sum_{i=0}^{2} B_i^\mathsf T(H-E_i I+\eta P)^{-1} B_i . $$

在 Hartree 单位下取 $\eta=1+E_2-E_0$，只移动已平均的三维子空间。$P B_i=0$，所以这一移动不改变补空间的精确解。低三根与外部根有间隔时，可用 Cholesky 分解求解移位后的正定方程。这样避免构造其余所有 CI 本征向量，也避免在公式中除以内部小能隙 $E_2-E_1$。真正需要检查的是平均空间边界 $E_3-E_2$。

一般等权 $N$ 态时，$P$ 投影到最低 $N$ 根，求和上限为 $N-1$，因子为 $2/N$，移位为 $\eta=1+E_{N-1}-E_0$。SA2 检查的是 $E_2-E_1$ 这一边界。

[响应实现](response.py)对每一根抽查 9 列线性方程，主方案 SA3 最大相对残差约 $1.04\times10^{-14}$。[小体系交叉检查](test_response.py)在 1,764 维随机测试中比较完整谱求和与投影求解，响应矩阵的相对 Frobenius 差小于 $5\times10^{-14}$。外层搜索使用[同一套轨道 Hessian 作用和预条件](../../stability/method.md)，从活性旋转块的两个低模和随机方向开始，检查 Ritz 残差及正负位移。

## 位移核验

采用 $\exp(\pm h K)$ 更新轨道，每次重解五个根。表中两侧能量为新三态平均能量减去未位移的平均能量。对称二阶差分应与解析曲率接近。

| 步长 $h$ / rad | 负侧 / Eh | 正侧 / Eh | 松弛曲率 / Eh·rad⁻² |
|---:|---:|---:|---:|
| 0.010 | +3.6440×10⁻⁷ | +3.4621×10⁻⁷ | 0.00710603 |
| 0.005 | +9.4330×10⁻⁸ | +8.3265×10⁻⁸ | 0.00710379 |

活性空间内部旋转 0.01 rad 后重解 CI，平均能量变化约 $1.05\times10^{-11}$ Eh。该冗余旋转给出了数值噪声的参照。沿最低模做一次局部牛顿试探，平均能量降低 $8.88\times10^{-11}$ Eh，$S_1-S_0$ 却上升 $1.41\times10^{-7}$ Eh，$S_2-S_1$ 下降 $6.52\times10^{-8}$ Eh。这说明能隙在当前梯度门限附近仍会随轨道变化。试探点没有代替原来的收敛结果。

[完整搜索历史](refined.json)保存五态能量、CI 残差、轨道梯度、自然占据数及每轮 Ritz 值。[正负位移数据](checked.json)给出每个试探点的能隙和投影。

## 复核

研究机上的 `root` 为 `/home/cbwang/bagel-opt-gpu`。以下命令在空输出目录中运行。依赖 NumPy、SciPy、已存档的闭壳和活性 MO、行列式 CI 系数及 AO 积分。首次测试为两种维度分别生成了诊断程序，整理后共用[同一个入口](../stability/stationary.py)。

```bash
here="$root/next/tools/gpu/research/casscf/sa3"
python="$root/gpu4study/py/bin/python"
run="$root/sa3-1220/gpu"
common="$root/stability-1220"
table="$root/cas-all-1219/tables/cas10-10.bgcsf"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
taskset -c 0-7 "$python" -B "$here/large/test_response.py" "$root/cas-iter/cas8.bgcsf"
taskset -c 0-7 "$python" -B "$here/stability/stationary.py" \
  "$common" "$table" "$run/expanded" expanded --tol 1e-7 --maxiter 50 --check
taskset -c 0-7 "$python" -B "$here/large/terminal.py" \
  "$common" "$table" "$run/sa2expanded" fixed/expanded.npz sa2-strings.json
taskset -c 0-7 "$python" -B "$here/stability/stationary.py" \
  "$common" "$table" "$run/sa2expanded" sa2expanded --tol 1e-7 --maxiter 50 --check
taskset -c 0-7 "$python" -B "$here/stability/stationary.py" \
  "$common" "$table" "$run/../seeds/continued" continued --tol 1e-7 --maxiter 50 --check
```
