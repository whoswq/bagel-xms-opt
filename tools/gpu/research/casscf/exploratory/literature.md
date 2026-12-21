# 激发态归属与文献依据

[单卡性能基准](../stable/README.md)按指定体系和输入比较后端。这里整理文献中的垂直激发、几何和活性轨道信息，并保留固定轨道上的独立分析。对照不同方法或几何时，需要先用对称性、跃迁密度和振子强度辨认电子态。文献数值不参与 CPU 与 GPU 的能量一致性检验。

## 水与富烯

**水。** [Rubio 等，JCP 128, 104305，表 III](https://roderic.uv.es/rest/api/core/bitstreams/17bab6bd-4797-4250-9616-bb300b9da782/content#page=4)的 MS-CASPT2 低能单重激发为 7.50、9.27、9.86、9.95 eV，第一条涉及 3s 与 4a₁ 成分。[Loos 等，表 1](https://arxiv.org/pdf/1807.02045#page=10)的 exFCI/aug-cc-pVQZ 前三条为 7.68、9.46、10.02 eV。项目采用 [cc-pVTZ](../stable/inputs/watertz.json)，没有额外的弥散函数。O–H 为 0.9085 Å，键角 112.805°，Rubio 的结构为 0.958 Å、104.5°。分析高激发态时需检查轨道展宽、几何差异和激发态对称性。

**富烯。** [JCTC，DOI 10.1021/acs.jctc.5c01276，表 1](https://doi.org/10.1021/acs.jctc.5c01276)在平面基态极小点使用三对 π/π* 轨道，SA2-CAS(6,6) 垂直激发 4.03 eV，加 CASPT2 后为 3.25 eV。[Palmer 等，表 I 左栏](https://research-repository.st-andrews.ac.uk/bitstream/handle/10023/32499/Palmer_2025_JCP_Singlet-excited-states-fulvene-6_6-dimethyl_CC.pdf?sequence=1#page=5)的平面构型 MRD-CI 给出 3.701 和 5.239 eV 的两个 ππ* 态，表中排除了双激发态。项目[构型](../stable/inputs/fulvene.json)各原子到最佳拟合平面的 RMS 距离约 0.081 Å。不同构型的根序和组态需分别确认。

## 噁唑与反式二苯乙烯

**噁唑。** [Geng 等，JPCA，表 1](https://mediatum.ub.tum.de/doc/1580136/document.pdf#page=3)在基态优化构型用 ADC(2)/aug-cc-pVDZ 得到 6.41、6.48、6.51 eV，分别为 ππ*、nπ* 和 πσ*。三者跨度 0.10 eV，特别需要区分较暗的 nπ* 和具有弥散成分的态。[Rossi 等，表 II、V](https://iopenshell.usc.edu/pubs/pdf/pra-114-053104.pdf#page=10)列出的 EOM-CCSD 价激发落在 6.76–8.06 eV。仅按根序比较无法识别低能暗态。建议检查氮孤对、环 π 轨道、弥散轨道在终态活性空间的权重。

**反式二苯乙烯。** [Molina、Merchán 与 Roos，表 2](https://doi.org/10.1021/jp9624109)在平面 C₂h 构型的四个低价态，按 1¹Bᵤ、2¹Bᵤ、2¹A<sub>g</sub>、3¹A<sub>g</sub> 的次序，CASSCF(14,12) 为 5.42、6.05、5.41、5.92 eV，LS-CASPT2 为 3.77、4.07、4.13、4.95 eV。其中强跃迁为 2¹Bᵤ。[de Wergifosse 等，表 II](https://research.dial.uclouvain.be/server/api/core/bitstreams/bf8631bf-5b3c-4ed4-9e03-9478c47a4dc5/content#page=6)的 EOM-EE-CCSD 前四根为 4.55、4.81、4.85、5.27 eV，最低 1¹Bᵤ 为强跃迁。项目[重建构型](../full_inputs.py)含 +14°、−11° 苯环扭转。比较不同扭转角下的亮态需要核对跃迁强度。

## TPE 和萘优先做态归属

**四苯基乙烯。** [Tran 等，计算方法](https://pubs.rsc.org/en/content/articlehtml/2019/cp/c9cp00691e)及[补充表 S1–S2](https://www.rsc.org/suppdata/c9/cp/c9cp00691e/c9cp00691e1.pdf#page=2)对气相优化几何的 ADC(2)/def2-TZVPD 给出 4.12 和 4.55 eV，振子强度分别为 0.4517 和 0.0008。项目用[合成单体](../../../inputs.py)，中央 C=C 为 1.34 Å，苯环扭转 50°。这几项差异同时涉及几何、态平均、活性空间、态身份和动态相关，不能归因于某一项。

[现有终态分析](../sa3/active/README.md)显示十条态平均自然轨道的紧致 π 权重达 94.49%–99.42%。在优化轨道上补入一个弥散方向，只重解固定轨道 CI，间距便由 0.02088 增到 0.0660 eV。RHF 89 的紧致 π 权重很低，不能直接等同于文献其他方法的最低虚轨道。优先比较振子强度和自然跃迁轨道，再在同几何下检查活性空间敏感性。

**萘。** [do Monte 等，表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10683019/#tbl2)的完整价层 π 空间 SA-CASSCF/aug-cc-pVDZ 对 ¹Lᵦ 和 ¹Lₐ 分别给出 4.22 和 6.41 eV。同表最佳估计为 4.27 和 4.90 eV，离子性较强的 ¹Lₐ 对动态相关尤其敏感。[Sauri 等，表 7 c 列](https://unige.ch/sciences/chifi/publis/refs_pdf/ref01208.pdf#page=9)仅含价层 π 激发的 MS-CASPT2(10,10)/TZVP 为 4.26 和 4.62 eV。不同态平均条件下，轨道分别优化，相同的根序不一定对应同一电子态。

[QUESTDB 表 2，条目 317–328](https://mveril.github.io/files/2021-02-17-QUESTDB-A-database-of-highly-accurate-excitation-energies-for-the-electronic-structure-community.pdf#page=24)收录的萘单重激发含价态和里德堡态。项目采用 [Baker 优化起点](https://github.com/psi4/psi4/blob/e22f6fbec61193605016155fff6ac3ec3f4fd99e/psi4/share/psi4/databases/BAKERJCC93.py#L760-L781)，下文的独立试验从连续 MO 30–39 出发。与文献的几何、活性轨道选取和动态相关处理均可能影响能量。

### 萘 SA3 的收敛轨道和跃迁密度

独立导出 GPU 最终轨道，另用 PySCF 2.15.1 在这些固定轨道上重建三态单重态 CI。固定轨道 CI 相对 BAGEL 的最大态能差为 1.80e-11 Eh，最大能隙差为 1.71e-13 Eh。这里没有重新优化轨道，与独立 CPU 从 RHF 开始的验收分别记录。[分析程序](scale/sa3_character.py)和[数值结果](scale/sa3_character.json)可追溯系数与日志摘要。

**活性空间没有覆盖完整十条价层 π 轨道。** 分子位于 xy 平面。将平面反射的奇子空间投影到十条收敛活性轨道上，投影矩阵有八个特征值接近 1，另两个接近 0。每个碳取两组最紧致的 p_z 壳层建立独立投影，八个显著特征值为 0.892–0.986。两个反射偶方向的具体化学归属尚未确定。这里确认的是子空间的维度，不依赖优化后十条轨道的排列方式。

| GPU 跃迁 | 垂直能 / eV | 振子强度 | 跃迁偶极主方向 | 主要自然跃迁轨道对的权重 |
|---|---:|---:|---|---|
| S₀→S₁ | 4.60810 | 0.00143 | 长轴 y | 50.97%、46.25% |
| S₀→S₂ | 5.82775 | 0.16169 | 短轴 x | 94.30% |

权重是跃迁密度奇异值的平方占其平方和的比例。两条跃迁的主要空穴和粒子轨道对分子平面反射均为奇，紧致碳 p_z 投影超过 90%。[低能多并苯跃迁的偏振方向](https://www.chem.ucla.edu/dept/Faculty/dxn/pdf/jctc_2011.pdf#page=1)和[萘的组态与振子强度，表 1](https://link.springer.com/content/pdf/10.1007/s00214-020-02697-7.pdf#page=3)支持将 S₁、S₂ 分别初步归为 ¹Lᵦ、¹Lₐ 型 ππ* 态。当前正交偏振和强弱差异比单看能量更有辨别力。该判断仅适用于这组 SA3 轨道。

### 萘的自动选轨

**[诊断输入](scale/inputs/naphthalene.json)指定了活性空间的大小，原始 RHF 能量排序决定了初猜的具体轨道。** 全 π 模型的化学目标是十个碳各贡献一个垂直于环面的 2p_z 方向，即五条占据 π 和五条虚 π*。选取前线连续十条轨道不能保证覆盖这些方向，尤其在含弥散函数的大基组中。SA3 只规定参与平均的态和权重。

| 阶段 | 占据一侧 | 虚轨道一侧 |
|---|---|---|
| 原始 RHF 连续窗口 | MO 30–34 中只有 31–34 为 π。MO 27 在窗口外 | MO 35–39 全部对分子平面反射为偶，没有 π* |
| SA3-CASSCF 收敛 | 基态有四条近双占据的 π 型自然轨道，另有一个 π 方向留在非活性双占据空间 | 有四条低占据的 π 型自然轨道。活性空间另有两个偶方向 |
| 在同一 RHF 上单独做 AVAS | 自动找到 MO 27、31–34 张成的五维空间 | 自动从全部虚轨道旋转出五个匹配方向 |

[初猜与终态的投影和密度矩阵](scale/sa3_character.json)显示，三个态在活性 π 子空间内的平均电子数分别为 8.00039、8.00035 和 8.00062。两个偶方向的态平均自然占据数为 1.98028 和 0.01927。非活性空间内唯一的奇方向由原始 MO 27、31、33 分别贡献约 50.85%、42.70% 和 6.43%。这说明轨道优化确实找回了部分原来缺少的方向。终态遗漏的占据方向已经是线性组合，不能再用单个原始 MO 27 指代。计算仍包含完整 CAS(10,10) 组态，不能等同于只算 CAS(8,8)。

[AVAS 方法](https://arxiv.org/abs/1701.07862)在占据、虚子空间中分别对目标原子轨道的投影矩阵对角化。[本次离线程序](scale/sa3_avas.py)使用原 GPU RHF 系数，以十个 C 2p_z 为目标，采用 MINAO 和投影阈值 0.2。该阈值只用于选轨。[结果](scale/sa3_avas.json)中，第五与第六个投影本征值在占据侧为 0.9894 和近零，虚侧为 1.0000 和 0.0106，五加五的分界清楚。十个选中方向对平面反射均为奇。

只填轨道编号会损失虚空间信息。把原始虚轨道对 AVAS 五维虚空间的投影权重由高到低排序，前五项之和除以 5 只有 61.25%。这是子空间的几何重叠比例，不代表能量精度或电子数。[初猜示例](../../../../../examples/active_guess/README.md)说明如何在求解器中使用旋转后的轨道。收敛后仍需检查十个方向的覆盖情况。

## 环氧乙烷与后续验证

[环氧乙烷的八组终态分析](oxirane_selection/README.md)用收敛轨道重建单重态 CI。SA3-CAS(6,7) 的两个激发具有文献预期的氧孤对到弥散轨道特征，但相对 [SAC-CI 表 2](https://qcri.or.jp/lab/wp-content/uploads/2011/07/p365.pdf#page=4)分别低约 0.73、0.55 eV。SA3-CAS(10,8) 第二条激发能看似更接近，空穴性质却变了。

后续光谱核查应独立于计时。在项目固定几何上先导出终态自然跃迁轨道、振子强度、主要组态与对称性，按态性质认根。若要分辨几何和相关能的影响，再独立复现文献几何、空间和方法。本文没有用文献值替代任何 CPU 参考，也没有进行 CASPT2 计算。
