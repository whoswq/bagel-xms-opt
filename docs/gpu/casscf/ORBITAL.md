# 轨道梯度与微迭代

[CASSecond::compute](../../../src/multi/casscf/cassecond.cc) 取得轨道 $C$、一二阶密度和白化三中心积分 $B^P_{\mu\nu}$ 后构造轨道更新。符号见[主流程](FLOW.md)，记 $o=c+a$。

1. [半变换](../../../src/multi/casscf/cuda/df/active.cuh)计算 $U^P_{\mu i}=\sum_\nu B^P_{\mu\nu}C_{\nu i}$，再左乘所需轨道。首步为 $O(qn^2o)$，完整缓存为 $O(qno)$。活性两电子积分由变换结果的 Gram 矩阵得到，利用实数轨道对称性，计算量为 $O(qa^4)$。主机和设备分别使用[投影 DF](../../../src/casopt/df_projected.h)和[驻留或分块表示](../../../src/multi/casscf/cuda/resident.cuh)。
2. 主机组合闭壳与活性 Fock、二阶密度贡献 Q，并取广义 Fock 的反对称部分。在双占、活性和虚轨道空间之间优化 $d=ca+cv+av$ 个独立转动。对称性和冻结约束可进一步缩小空间。
3. [分母](../../../src/casopt/denominator.h)按输入选择对角近似或批量构建。CC、CA 和 AC 块用完前可占用空闲响应区，最多 $qo^2$ 个元素。两种混合投影分别生成。分母异常或重试会触发保护性重算。
4. [松弛 Hessian](../../../src/casopt/relaxed_hessian.h)和[设备作用](../../../src/multi/casscf/cuda/orbital/hessian.cuh)对方向 $x$ 计算约化作用 $(H_{oo}-H_{oc}H_{cc}^{-1}H_{co})x$。下标表示轨道与 CI 分块，逆作用仅在允许的投影空间内求解。可保持 $m$ 个方向及像，存储为 $O(dm)$，避免显式存储 $d^2$ 个矩阵元。
5. [微迭代](../../../src/multi/casscf/cuda/orbital/micro.cuh)与[投影 RFO](../../../src/casopt/projected_rfo.h)求受信赖半径限制的步长。试探算术在构造预条件前选定，病态分母、停滞及拒步会恢复保护计算。流式布局关闭不兼容的试探缓存。[轨道更新](../../../src/multi/casscf/cuda/orbital/update.cuh)生成下一组系数，由下一宏步核对实际能降。

显存不足时先缩小缓存和面板，不能驻留的微迭代由主机控制。保留[信赖域](../../../src/casopt/trust_region.h)的重试、负曲率和停止条件。显式轨道外推仅在满足[外推条件](../../../src/casopt/orbital_extrapolation.h)时使用。
