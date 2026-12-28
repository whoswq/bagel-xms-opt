# AVAS 初始活性轨道

闭壳层 RHF 或双重态 ROHF 收敛后，[active_guess::generate](../../../src/wfn/active_guess/active_guess.cc) 接收参考波函数、Fock 以及可复用的 AO 重叠矩阵。没有现成重叠时才重新构造。输入的原子、方向、成键和孤对目标见[选轨示例](../../../examples/active_guess/README.md)。

ROHF 参考的自然轨道按双占、单占、空轨道排序。单占轨道直接进入活性空间，双占和虚轨道分别投影和旋转。对 $N$ 个活性电子，选取 $(N-1)/2$ 个双占轨道和一个单占轨道，余下名额从虚轨道选取。诊断文件记录 `rohf_energy`、`nopen`、各轨道实际占据和 `singly_occupied` 来源。后续 CASSCF 的 `nspin` 必须与参考态一致。

1. [project](../../../src/wfn/active_guess/targets.cc) 将 MINAO 价层函数和 [`ao_shell` 指定的工作基函数](../../../examples/active_guess/README.md#过渡金属的两套-d-轨道) 放在同一组目标中，统一计算重叠和正交化。每个工作基收缩沿用对应中心的指数、归一化系数、原函数范围和全部球谐分量。若正交目标与分子轨道的重叠为 $P$，则轨道投影权重为 $P^TP$ 的相应对角元。
2. [select](../../../src/wfn/active_guess/select.cc) 分别在双占和虚轨道块保留指定的孤对和键方向，对余下的投影做奇异值分解。默认 `selection=frontier` 在候选过多时按 Fock 子块能量取舍，不足时从正交补空间补入。`selection=projection` 按奇异值降序取舍，候选不足或截断处的相邻奇异值平方之差不超过 $10^{-10}$ 时停止。此判据检查投影权重的简并，电子态能量的简并须另行检查。$m$ 个 MO、$t$ 个目标的投影矩阵占 $O(tm)$，稠密正交化和旋转至多需要 $O(m^3)$ 运算。
3. 用 $C'=CU$ 检查 $U^TU$、$C'^TSC'$ 及占据密度不变性，返回重排的 `Reference`。投影、选择、旋转和标签仍由 CPU 执行。`AVAS_TIMING` 将三个阶段分列。
4. 独立和嵌套方法均调用 `casscf_input`，从同一参考检查活性电子数、闭壳轨道及轨道编号。与显式指定冲突时报告错误，禁止按元素白名单重新推算。

[输入测试](../../../tools/active_guess/test_inputs.py)用闭壳层 Zn 原子的两套 d 收缩检查投影总权重、占据和虚轨道选择、简并截断，并用 Ar 原子核验工作基与 MINAO 的组合。运行方式见[初猜验证](../../../tools/active_guess/README.md)。
