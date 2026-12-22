# XMS 解析梯度和导数耦合

[Force::compute](../../../src/grad/force.cc) 读取 `forces.method` 和目标列表。[CASPT2Grad::compute](../../../src/smith/caspt2grad.cc) 先生成共同参考态、[能量](FLOW.md)、XMS 旋转和振幅。单目标与多目标均保留各自的态编号和耦合类型。

1. [GradEval::compute_batch](../../../src/smith/caspt2grad.cc) 按可用内存组织目标。共用不变的参考、积分和密度。调用 [Smith::precompute_lambda_batch](../../../src/smith/smith.cc) 准备[伴随解](AMPLITUDES.md)，只有算子、保留空间和排列一致时才共享作用。
2. [CASPT2::solve_gradient](../../../src/smith/caspt2/CASPT2.cc) 形成目标所需的密度及 CI 导数。`compute_Y_batch` 构造轨道与 CI 右端，保留态旋转和耦合特有项。跃迁量不可套用同态对称性。
3. [CPCASSCF::solve_batch](../../../src/grad/cpcasscf.cc) 求解[参考态响应](../casscf/RESPONSE.md)。设投影维数 $d$、同时处理的目标数 $b$、子空间宽度 $m$，方向及像的存储随 $O(dbm)$ 增长。预算收紧时可分批或顺序处理。设备复用只读面板和部分融合算子，主机仍参与组装、更新和归约。
4. 由 Z 和低阶密度形成有效密度。核坐标 $x$ 上的积分贡献包括 $D_\mathrm{eff}:\partial_x h$、两电子项及重叠响应。DF 收缩涉及 $O(qn^2)$ 个三中心和 $O(q^2)$ 个度量元素。主机仍生成积分导数壳块并处理核项，适用的收缩由[响应内核](../../../src/grad/cas_response.cu)加速。按目标返回梯度或耦合。

计时区分共同准备、λ、Y、Z、有效密度、积分导数及各目标独占部分。缓存未命中、提前退出及分批次数须结合日志解释。设备会话统计的传输不包括全部 SMITH、CI 或运行库分配。
