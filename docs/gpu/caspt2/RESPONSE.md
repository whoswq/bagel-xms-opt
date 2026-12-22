# XMS 解析梯度和导数耦合

[Force::compute](../../../src/grad/force.cc) 读取 `forces.method` 和目标列表。[CASPT2Grad::compute](../../../src/smith/caspt2grad.cc) 先生成共同参考态、[能量](FLOW.md)、XMS 旋转和振幅。单目标与多目标均保留各自的态编号和耦合类型。

1. [GradEval::compute_batch](../../../src/smith/caspt2grad.cc) 按可用内存组织目标。共用不变的参考、积分和密度。调用 [Smith::precompute_lambda_batch](../../../src/smith/smith.cc) 准备[伴随解](AMPLITUDES.md)，只有算子、保留空间和排列一致时才共享作用。
2. [CASPT2::solve_gradient](../../../src/smith/caspt2/CASPT2.cc) 形成目标所需的密度及 CI 导数。`compute_Y_batch` 构造轨道与 CI 右端，保留态旋转和耦合特有项。跃迁量不可套用同态对称性。
3. [CPCASSCF::solve_batch](../../../src/grad/cpcasscf.cc) 求解[参考态响应](../casscf/RESPONSE.md)。设投影维数 $d$、同时处理的目标数 $b$、子空间宽度 $m$，方向及像的存储随 $O(dbm)$ 增长。预算收紧时可分批或顺序处理。设备复用只读面板和部分融合算子，主机仍参与组装、更新和归约。
4. 由 Z 和低阶密度形成有效密度。核坐标 $x$ 上的积分贡献包括 $D_\mathrm{eff}:\partial_x h$、两电子项及重叠响应。DF 收缩涉及 $O(qn^2)$ 个三中心和 $O(q^2)$ 个度量元素。主机仍生成积分导数壳块并处理核项，适用的收缩由[响应内核](../../../src/grad/cas_response.cu)加速。按目标返回梯度或耦合。

## 目标间复用

- [CI 导数](../../../src/smith/caspt2/MSCASPT2_contract.cc)的若干三角块共享一个左操作数。至少两个乘积适合在设备运行且预算允许时，只登记最长的所需前缀。面板被下一块改写前即注销。通用 CSF 收缩模板不依赖 CUDA。
- 目标因主存预算分开求解时，单进程响应可将相邻两个含 CI 导数的目标留到同一次积分遍历。首个目标仅保留半变换和展开所需的小矩阵，下一次 λ 不保留上个目标的完整三中心密度。暂留前和展开前均按实时主存余量检查两份密度、壳索引表及预留空间。预算不足或第二份展开分配失败时依次收缩。有限核和 DKH 保留原路径。
- [Rys 积分导数](../../../src/integral/rys/_gvrr_drv.h)跳过虚拟 s 壳对应的恒等平移。按平移不变性恢复末中心分量，保留真实壳的排序与球谐变换。各目标仍按各自的能隙与耦合类型缩放。

`GradInt multi-target batch` 标识共用的积分遍历。`Effective densities (deferred DF)` 单列延后展开的时间。比较完整积分阶段时要保留有效密度构建，两个目标共用的时间只计一次。

计时区分共同准备、λ、Y、Z、有效密度、积分导数及各目标独占部分。缓存未命中、提前退出及分批次数须结合日志解释。设备会话统计的传输不包括全部 SMITH、CI 或运行库分配。
