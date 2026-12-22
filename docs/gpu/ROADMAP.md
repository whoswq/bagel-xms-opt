# 开发计划

| 优先级 | 问题 | 完成条件 |
|---|---|---|
| 近期 | [自旋标量二阶扩基与三阶能隙](../../tools/gpu/research/nevpt2/invariant/performance/scaling/README.md) | 减少 0h2p 投影和完整 MO 三指标变换，检验同一归档下的单卡及 CPU 时间。三阶在建索引前提取 2h2p 纯外部标量，单独核对能隙、总能、导数及索引内存 |
| 近期 | [新多态微扰的适用范围](../../papers/spin-scalar-dyall/README.md) | [乙烯小基组全电子 FCI](../../tools/gpu/research/nevpt2/invariant/torsion/README.md)和 [cc-pVDZ 双向比较](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/README.md)均已覆盖两套活性空间和三种预测。跟踪刚性 90° 的 XMS 重启差异。[两套 MR-CISD](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/mrci/README.md)给出相同的变号区间。对齐态平均的根集合，检验更高激发阶数及收敛的全空间参照，沿缝优化并比较完整分支平面。保留 6-31G* 同构型核验。跟踪 H₆ 和 NH₃ 扩空间时的轨道，分解误差抵消。继续核对 XMS 解析与数值耦合的剩余差异 |
| 当前 | 四苯乙烯在仅保留原始 DF 三角时，微迭代缓存受限 | 保持完整张量和独立终值通过。在相同 175 个宏步下复核缓存分配、每次 Hessian 作用与端到端计时，保留主机内存收益 |
| 当前 | 轨道外推对不同几何的稳定性 | 对反式二苯乙烯、环氧乙烷和 RPSB6 增加邻近几何、波函数重叠和负曲率检查，记录能隙、拒绝步及成本。保持显式启用 |
| 近期 | 萘的 4 和 8 线程 CPU 参考在 RHF 阶段已相差 4.251e−9 Eh | 对照相同输入的度量、白化和首个 Fock，从最早出现偏差的算子排查线程归约次序。[8 线程复跑](../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/naph-thread-check/results.json)复现了偏差 |
| 近期 | 小体系 RHF 首次库调用仍贵，少宏步体系受益较少 | 对水分别记录独立进程与多几何常驻运行。对萘和噁唑固定步数比较半变换、分母与 CI 开销 |
| 近期 | 确认诊断专用实现能否进一步隔离 | 生产与诊断构建分别验证，证明旧对照可以复现后再迁移 |
| 近期 | [CSF 投影压缩与 Davidson 方向复用](../../tools/gpu/research/casscf/guga/trials/README.md) | 核验大空间紧门限的独立 CPU 参考及波函数重叠，测试主机 CSF 接口、保守预检和分配失败回退。对照带宽校准，并在满足 CI 缓存需求时保留较大的 DF 分块 |
| 近期 | [原 CSF 与 GUGA 单卡选择器](../../tools/gpu/research/casscf/guga/choice/README.md) | 在固定分子和 CAS 下分别改变基组与根数，核对隐式和装配的成本估计。复核富烯、萘的逐步波函数重叠及真实低显存回退。保留单独的逐态容量实验 |
| 近期 | [CI 激发表压缩](../../tools/gpu/research/casscf/guga/README.md)的整程收益 | 在相同预算下对照原表打包与 GUGA 生成，覆盖占据数缓存、显式 H 和有序 RDM。分开核算 RHF 与 CI 峰值，验证低显存预检和回退 |
| 近期 | [隐式 CI 跳零和密度矩阵拆分](../../tools/gpu/research/casscf/guga/OPTIMIZATION.md)的适用范围 | 在原表上复用零行判定，计入索引和编码工作区，按完整作用时间选择。验证小矩阵、单根及内存受限回退，避免将同态恒等式用于跃迁密度 |
| 近期 | [连续单卡 GUGA 五态 CASSCF](../../tools/gpu/research/casscf/guga/dpp16/FULL.md) | 核验两次精度切换、常驻求解器和面板复用的整程时间与终值，补测拒步恢复。检查初始换根与轨道梯度回升 |
| 近期 | [带宽和内存约束下的 Davidson](../../tools/gpu/research/casscf/guga/dpp16/SCHEDULING.md) | 按实测传输和剩余根数更新下一次重启的列预算。验证多组初猜、共享带宽、物理低显存条件下的收敛和完整时间 |
| 近期 | [五态 CAS(16,16) 单卡试算](../../tools/gpu/research/casscf/guga/dpp16/README.md) | 检查更换初猜后的低根完整性，比较 PCIe 传输和重启代价，验证跨宏步复用及显存、内存上限 |
| 近期 | [三态 CAS(14,14) 单卡路径](../../tools/gpu/research/casscf/guga/avas14/README.md)验证 | 用同一 AVAS 输入独立收敛 CPU 参考，核对近简并根的逐步波函数重叠、活性轨道成分、密度和能隙。补测显存不足时的回退 |
| 近期 | [SC-NEVPT2](nevpt2/README.md) 的多根验证与调度 | 基于[单卡整程结果](../../tools/gpu/research/nevpt2/FUSION.md)，补齐[四苯乙烯](../../tools/gpu/research/nevpt2/TPE.md)的重复计时，扩展到多根与全部微扰能隙。优先分解 RPSB6 的活性矩阵与 CSF 行生成、四苯乙烯的外部归约与 Fock。区分 Ozaki II、分块及核融合的独立收益，复测不同显存预算 |
| 近期 | [XMS-CASPT2](caspt2/README.md) 的分母、源项与导数 | [DF 交接和 aibj 共享](../../tools/gpu/research/caspt2/DF.md)之后，继续分解 SA8 的 RDM、分母及大外部空间的迭代时间。复测 Ozaki II 的整段收益和低显存回退，评估另外七个扇区的变换融合。扩展多右端、梯度与非绝热耦合 |
| 待研究 | [共同 Dyall 分区微扰](../../tools/gpu/research/nevpt2/invariant/cubic/README.md) 的精度和扩展性 | 压缩三阶外部作用的索引与伴随积分密度，复用轨道分区拓扑，验证设备内存与端到端时间。优化乙烯和苯的最低能量交叉点。检验有机分子真实共振、有限距离低自旋解离及独立体系收缩误差。降低小空间启动和大空间 CPU 成本，测试显存常驻与更大空间的整程 |
| 待研究 | CASPT2 离线联合队列 | 将源项、范数与残差三队列的单块验证扩展到真实多块张量。核对跨队列复用时振幅版本与活跃内存，逐项检查张量和分子终值 |
| 暂缓 | 多卡并行 | 单卡精度、性能及显存基线稳定后再评估通信与分区 |

新任务先查[已做过的尝试](DECISION.md)。完成后将验证范围和遗留限制写入[状态页](STATUS.md)，这里仅保留未完成事项。
