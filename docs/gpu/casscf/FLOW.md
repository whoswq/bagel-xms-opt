# 二阶 CASSCF

[CASSecond::compute](../../../src/multi/casscf/cassecond.cc) 接受 `casscf` 或嵌套在微扰、解析导数中的参考态请求。[CASSCF 构造](../../../src/multi/casscf/casscf.cc)从几何和参考轨道确定双占、活性、虚轨道数 $c,a,v$，以及自旋、根数、权重和 CI 表示。初猜可来自 [AVAS](../active_guess/FLOW.md) 或已保存的参考态。固定轨道由 [CASNoopt](../../../src/multi/casscf/casnoopt.h) 处理。

## 准备轨道和积分

态平均目标为 $\sum_I w_I\langle\Psi_I|H(C)|\Psi_I\rangle$。共同轨道 $C$ 保持正交，各态 CI 向量在同一活性空间内正交。设 AO 维数为 $n$，辅助维数为 $q$。

1. [配置](../common/DISPATCH.md)先确定各阶段的设备。主机可用原始 DF 或 [PackedWhitenedDF](../../../src/casopt/df_store.h)。设备分支要求压缩白化 DF、投影 Hessian 及非空双占和活性空间。
2. [make_cas_df](../../../src/multi/casscf/cuda/resident.cuh) 接受主机数据或 [RHF 或 ROHF 的所有权交接](../rhf/DF.md)。按表示只白化一次。三角存储需 $qn(n+1)/2$ 个数。显存不足时优先尝试主机保存三角、设备分面板收缩。主存也不足时，有完整主机 AO 才能退回原始实现。无可用输入则报告容量错误。
3. 构建 [CI 求解器](CI.md)，用 `CasCIScope` 限定设备上下文的有效期。原生单重态和双重态 CSF 可并行预读激发表，FCI 初始化后再核对两自旋的电子数。双重态使用完整表，沿用轨道更新和拒步恢复逻辑。

## 宏迭代和输出

每次更新轨道后重算活性积分、CI 根及约化密度。用新能量核对上一步预测和信赖半径，拒步时恢复旧解。通过[轨道优化](ORBITAL.md)构造 Fock、Q 和反对称梯度，检查收敛，未收敛才生成分母、解微迭代并旋转轨道。自然轨道变换经 `run_trans_natorb` 同步轨道和 CI。末步按输入半正则化。

微迭代按当前 AO 数、占据空间维数和可用工作区选择[逐方向半变换或占据对预收缩](ORBITAL.md#复用与融合)。每次更换轨道或切换模数都使预收缩结果失效。信赖域求解保留设备上的方向及其像，小投影矩阵可由主机对角化。

`conv_to_ref` 交出轨道、轨道能量、态能量和 CI 波函数。[PT2 交接](../../../src/casopt/pt2_handoff.h)只向兼容的直接消费者保留完整白化 DF。流式面板不能充当完整张量。[解析响应](RESPONSE.md)另需可取得的原始 AO。宏微步、拒步、积分变换和分母计时由 [Profile](../../../src/casopt/profile.h) 汇总。
