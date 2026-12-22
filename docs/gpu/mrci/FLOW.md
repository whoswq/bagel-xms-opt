# 内收缩 MRCI

标准任务将 `title=smith`、`method=mrci` 接在[多态参考](../casscf/FLOW.md)后面。需要开启 SMITH。[Smith::compute](../../../src/smith/smith.cc) 将参考轨道、态能量、CI 波函数、积分和分块信息交给[实数 MRCI::solve](../../../src/smith/mrci/MRCI.cc)。参考态可由单卡计算，以下 MRCI 队列和 Davidson 求解在 CPU 执行。

1. 对每个目标根初始化参考系数。按 bra、ket 选取密度并由 `make_sourceq` 构造源项。保留跃迁方向及各扇区排列。[SpinFreeMethod](../../../src/smith/spinfreebase.cc) 为每个态对存储完整四阶密度。即使分母按根构建，范数与残差仍需非对角四阶密度，例如 [Gamma85](../../../src/smith/mrci/MRCI_gamma.cc)。对 $r$ 个态和 $a$ 个活性轨道，主存需求可达 $O(r^2a^8)$。[队列](../../../src/smith/queue.cc)驱动生成的局部张量任务。
2. 在非正交收缩基中解 $HC=SCE$，$S$ 为范数矩阵。先将参考态送入 Davidson，再由残差和分母更新振幅。范数与 Hamiltonian 队列分别生成作用，归一化后更新投影问题。SS-SR 分母的本征基逐态独立，`update_amplitude` 在[同一态内回变换](../../../src/smith/spinfreebase_update.cpp)。只有共用本征基的 MS-MR 才能在预条件时跨态回变换。每个目标根按 $\lVert Hc_i-E_iSc_i\rVert_2/M^{1/4}$ 检验残差，$M$ 为残差张量元素数。
3. 对 $m$ 个方向，振幅、像和范数向量需要 $O(Mm)$ 存储。新增投影列为 $O(Mm)$，小矩阵求解至多为 $O(m^3)$。实际作用取决于各扇区的块尺寸和状态对数量。块存储及分布由 [Tensor](../../../src/smith/tensor.cc) 和 [Storage](../../../src/smith/storage.cc) 管理。
4. 恢复冻结核和核排斥能。按请求使用参考权重计算 +Q 及旋转修正。核对 `MRCI_PROFILE` 的迭代和作用次数、`MRCI_STATE` 的逐态残差与能量，以及 `MRCI_Q`、`MRCI_QROT` 的实际输出。未生成的修正保留缺测。

未编译 SMITH 时入口会报错。当前[基准适配器](../../../tools/gpu/bench/methods/mrci.py)仅支持能量任务，报告中单列 CPU 求解器，避免将参考态设备覆盖计入 MRCI 作用。
