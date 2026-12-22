# 有限参数下的准简并 Dyall 微扰

这里推导的联络限于模型态。包含物理一阶外部振幅的定义及其导数见[归一化和态响应](../analytic/README.md)。低自旋片段的收缩扩展见[自旋标量证明](../scalar/DERIVATION.md)。

下文指定能量、规范、响应和误差项。分子结果及复算入口见[验证报告](README.md)，激发类别与积分约定见[实现定义](../HISTORY.md#共享收缩)。方法的基础是[规范 Van Vleck 与 Dyall 分区](https://doi.org/10.1063/1.4939752)。有限阻尼的标量核与 [σ² 正则化](https://doi.org/10.1021/acs.jctc.2c00368)同形。这里给出与代码中非对角元相符的有限参数推导，未假定其等于已有的 DSRG 或 CASPT2 能量。

## 1　固定模型空间和分区

无自旋轨道耦合，空间轨道实正交。用 $C$ 表示 $m$ 个正交 CAS 态组成的列矩阵，允许复数换基。$P=CC^\dagger$ 必须约化 CAS 哈密顿量。随几何变化时还要选择完整且与其余同对称性根隔离的簇。设共同的零阶算符在模型上为 $A=C^\dagger H C$，外空间上为 $D$。在闭壳和虚轨道分别半正则化的基中，用等权系综 $P/m$ 的自旋求和密度构造共同 Fock 算符。扣除相同的芯能后

$$
D=\bigoplus_\mu (H_{\rm act}^{N'_\alpha,N'_\beta}+\delta_\mu I),\quad
\delta_\mu=\sum_{a\in\mu}\epsilon_a-\sum_{i\in\mu}\epsilon_i,\quad
B=\operatorname{col}_\mu(Q_\mu H C).
$$

$\mu$ 枚举一次电子哈密顿量可达的闭壳空穴和虚粒子串，$Q_\mu$ 在此式表示抽取该块系数的映射。其余纯 CAS 根因约化条件与 $P$ 无直接耦合。以下 $D,B$ 可以是完整空间的矩阵，也可以是一开始就确定的 Galerkin 投影。$\operatorname{Herm} X=(X+X^\dagger)/2$。

在矩阵空间配备 Frobenius 内积。$\mathcal L X=DX-XA$ 自伴，在两侧本征基上的本征值为 $d_{ri}=z_r-e_i$。取全程同一 $s>0$，量纲为 $E_h^{-2}$。规定

$$
f_s(d)=\int_0^s d\,e^{-t d^2}\,dt,\qquad
T=-f_s(\mathcal L)B,\qquad
K=\operatorname{Herm}(B^\dagger T),\qquad H_{\rm eff}=A+K.
\tag{1}
$$

因此 $f_s(0)=0$，在非零点为 $(1-e^{-sd^2})/d$。$f_s$ 是整函数。对非零频率，$s\to\infty$ 时在完整空间恢复对称化的非收缩二阶 Van Vleck 表达式。若 $B$ 在零频率有非零分量，未阻尼的 $\mathcal L T=-B$ 没有解。

## 2　有限阻尼的二阶酉变换

引入计阶参数 $\lambda$，固定轨道、根、平均密度和收缩基。定义

$$
H_0=\begin{pmatrix}A&0\\0&D\end{pmatrix},\quad
V=\begin{pmatrix}0&B^\dagger\\B&V_{QQ}\end{pmatrix},\quad
S=\begin{pmatrix}0&-X^\dagger\\ X&0\end{pmatrix},\quad
X=-g(\mathcal L)B,\quad g=f_{s/2}.
$$

令 $U=\exp(\lambda S+\lambda^2\operatorname{diag}(J,0))$，$J^\dagger=-J$。展开 $U^\dagger(H_0+\lambda V)U$。一阶的 $QP$ 块和二阶的 $PP$ 块分别为

$$
\begin{aligned}
R&=B+\mathcal L X=e^{-s\mathcal L^2/2}B,\\
K_0+[A,J]&=\left([V,S]+\tfrac12[[H_0,S],S]\right)_{PP}+[A,J],\\
K_0&=2\operatorname{Herm}(B^\dagger X)
+\operatorname{Herm}[(\mathcal L X)^\dagger X]
=\operatorname{Herm}[(B+R)^\dagger X].
\end{aligned}
$$

$V_{QQ}$ 对上述两块没有贡献。通常 $K_0$ 的非对角元与式 (1) 不同，需确定模型内部规范。固定 $r$ 时写 $g_i=g(d_{ri})$、$p_i=d_{ri}g_i$、$b_{ri}=\langle r|B|i\rangle$。利用 $2g_i-d_{ri}g_i^2=f_s(d_{ri})$，逐项相减得

$$
(K-K_0)_{ij}=\tfrac12\sum_r b_{ri}^* b_{rj}(g_i-g_j)(p_i-p_j).
$$

令 $g[x,y]=(g(x)-g(y))/(x-y)$，重合节点取 $g'(x)$。由于 $d_{ri}-d_{rj}=-(e_i-e_j)$，取

$$
J_{ij}=-\tfrac12\sum_r b_{ri}^* b_{rj}\,g[d_{ri},d_{rj}]\,(p_i-p_j).
\tag{2}
$$

交换 $i,j$ 并共轭验证 $J^\dagger=-J$，且 $[A,J]=K-K_0$。重合模型根上的该块为零，构造没有逆模型能隙。由此

$$
[U^\dagger(H_0+\lambda V)U]_{PP}=A+\lambda^2 K+O(\lambda^3).
$$

**结论只对变换后的模型块成立。** 有限 $s$ 下 $R$ 通常非零，忽略它仍可能改变二阶本征值。若 $A=D=0$、$B=b\ne0$，精确两能级的一阶劈裂为 $2|\lambda b|$，单根模型的式 (1) 给零。这直接排除了有限核自动恢复真实共振的说法。`shared` 的部分列使用真实源 $B$。若改变 $\lambda$ 时连列也重建，就改变了投影，不能再用上面的固定分区计阶。[缩放反例](../audit/README.md)给出数值。

## 3　模型酉变换、收缩和自旋

令 $C'=CU_m$，$U_m$ 为任意酉阵。$P$ 和平均密度不变，$A'=U_m^\dagger A U_m$，$B'=B U_m$。由 $\mathcal L'(Y U_m)=(\mathcal L Y)U_m$，逐项作用幂级数可得

$$ H_{\rm eff}(CU_m)=U_m^\dagger H_{\rm eff}(C)U_m .\tag{3} $$

这也适用于下文同系数的多项式。所有本征值及能隙不变。模型边界切开严格简并簇时，换一个同维子空间会改变 $P$。此时即便 CAS 残量为零，式 (3) 也不保证结果相同。

共享收缩的算符列 $Z$ 按[八类定义](../HISTORY.md#共享收缩)拼接。源列取 $B_\mu/(1\,E_h)$，保证与算符图像同量纲。令

$$
M=\begin{pmatrix} Z \\ \eta I \end{pmatrix}=Q R_q,\quad Q=\begin{pmatrix}Y\\F\end{pmatrix},\qquad
\bar D=\operatorname{diag}(D,I_{\rm op}\otimes A+\delta I),\quad
\bar B=\begin{pmatrix}B\\0\end{pmatrix},\quad
\tilde D=Q^\dagger\bar DQ,\quad \tilde B=Q^\dagger\bar B.
$$

此处 $D$ 是一个含外部位移的物理块。守恒中性激发先分出完整模型块，剩余列扣掉其分量，模型块另作精确直和。因 $M^\dagger M\succeq\eta^2 I$，$\eta>0$ 时 $M(M^\dagger M)^{-1}M^\dagger$ 随输入光滑，即使 $Z$ 降秩也成立。换基时 $Z'=Z V$，$V=I_{\rm op}\otimes U_m$，且 $M'=\operatorname{diag}(I,V^\dagger) M V$。同一变换同时作用于辅助块，所以正交基内部的酉自由度抵消，式 (3) 仍成立。外部严格简并轨道的正交混合要求包括同类全部源，见[独立审计](../audit/README.md)。

**自旋。** 完整响应使用自旋标量的分区并保留所有外部自旋伙伴。在完整多重态表示上，$H_0,H$ 与总自旋变换对易，源和 $\mathcal L$ 交织这些表示，式 (1) 也交织。故在每个总自旋 $S$ 的重数空间上得到 $H_S\otimes I_{2S+1}$。逐自旋串单独压缩的 `shared` 可能破坏这个性质。

[`solve_spin`](../model.py)在固定 $M_S=M$ 上先检验 $(I-P)S^2 C=0$，用 $S^2=M(M+1)I+S_-S_+$ 分解总自旋，再反复应用 $S_+/\sqrt{(S-M)(S+M+1)}$。升阶算符在该块内等距，且与自旋标量哈密顿量交织。每个 $S$ 独立用最高权空间和该块的平均密度求解，再用逆等距映射拉回。因此同一多重态取不同磁分量得到相同结果，异自旋间矩阵元为零。换输入基只改变每个重数空间内的基，式 (3) 保持成立。这个定义会改变跨自旋平均场，也没有证明 `shared` 的外部振幅本身是自旋本征函数。无自旋轨道耦合时才可用此分块。

## 4　分离片段和缺失的乘积态

假设两片段正交且无相互作用，活性与非活性划分可分，密度边缘、固定参数和算法与单独片段一致。在固定局域磁分量的完整乘积空间中 $A=A_L\otimes I+I\otimes A_R$。一次作用 $H_L+H_R$ 只能在一个片段产生外部激发，两个来源正交。左激发块有 $B=B_L\otimes I$，$D=D_L\otimes I+I\otimes A_R$，从而

$$
\mathcal L_{LR}(Y\otimes I)=(D_LY-YA_L)\otimes I.
$$

这对任意多项式和式 (1) 都成立。`shared` 还需确认投影保持该结构。粒子数或磁分量改变的局域列由片段量子数分开。中性局域列减去模型分量后为 $(I-P_L)O_L C_L\otimes C_R$，与右侧剩余列及转移块正交。单外部指标的物理源局域。对应的 Gram 因而是左片段 Gram 乘旁观单位阵。在物理块和辅助块中，$A_R$ 的总系数为 $Y^\dagger Y+F^\dagger F=I$。交换片段再相加，得到

$$
H_{\rm eff}^{LR}=H_{\rm eff}^L\otimes I+I\otimes H_{\rm eff}^R.
\tag{4}
$$

**耦合开壳层。** 对 `full` 和下文递推，可以先把每个片段同一自旋的全部磁分量包括进完整乘积，记作星号空间。令 $W$ 在每一对局域根上应用同一组归一化 Clebsch–Gordan 系数，取固定的 $S,M$。全部根对都须保留。自旋标量的局域密度矩阵元不依赖磁分量，因此自旋求和后的边缘密度不变。用共同的物理 $D$ 和原分区，有 $A_* W=W A$，$B=B_* W$，继而 $\mathcal L(YW)=(\mathcal L_*Y)W$。所以 $H_{\rm eff}=W^\dagger H_{{\rm eff},*}W$。式 (4) 两个局域算符在各自磁分量上都是单位作用，耦合后仍满足式 (4)。`shared` 的 $Z$ 随模型缩小而改变，这一步不成立。[两个 H₃ 自由基](recurrence.json)和[合成积分](../audit/fixed_ms.json)都显示低自旋非加性。单独升到总自旋的最高权不能消除片段自旋纠缠。

**不完整的根列表。** 即使原本可加，先投影掉一对根再对角化一般也会改变能量。写 $H_*=\left(\begin{smallmatrix}H_{11}&H_{12}\\H_{21}&H_{22}\end{smallmatrix}\right)$。消去遗漏空间会产生 $H_{12}(E-H_{22})^{-1}H_{21}$，单取 $H_{11}$ 会丢失它，且重新平均还会改变分区。

若已知正交片段基及所求子空间系数 $X_{lri}$，左、右展开矩阵的列空间给出最小乘积包络。证明为，任一可行左空间必须含所有固定 $r,i$ 后的向量 $X_{:ri}$，右侧同理。两个正交投影对易且分别保持 $X$，乘积亦保持 $X$，故该选择可行且最小。[`separated`](../model.py)检查片段支撑为约化子空间后，先构造完整乘积谱，再报告与请求态的重叠。只适用于明确给定的独立片段。它无法从相互作用体系的几个根推断唯一的解离模型。

## 5　阻尼的界与模型扩展

用 $1-e^{-x}\le\min(x,1)$，有 $|f_s(d)|\le\min(s|d|,1/|d|)\le\sqrt{s}$，故 $\|T\|_F\le\sqrt{s}\|B\|_F$，$\|K\|_2\le\sqrt{s}\|B\|_2\|B\|_F$。实轴上 $|f_s'|\le s$，因为积分中导数的绝对值为 $|(1-2td^2)e^{-td^2}|\le 1$。有界性排除了数值发散，但 $s$ 变大时零点斜率也变大。

由第 2 节，残余耦合矩阵 $R=e^{-s\mathcal L^2/2}B$ 满足

$$
G=\sum_\mu R_\mu^\dagger R_\mu,\qquad
\max_{\|u\|=1}\|Ru\|=\sqrt{\lambda_{\max}(G)},\qquad
\rho=\operatorname{tr}(G)/\|B\|_F^2 .
$$

$B=0$ 时定义 $\rho=0$。式 (3) 同样适用于 $G$。`inspect_resonance=True` 返回最坏方向的绝对残量和 $G$，`max_residual_norm` 可拒绝该点。`shared` 的残量只针对其投影空间。共振诊断须结合参考权重、活性空间边界和外部通道，不能给出全 CI 能量误差上界。

将各自旋轨道串的 $\|R_\mu\|_F^2$ 按每个外部空穴或粒子出现一次累加。对严格简并的轨道簇整体求和，等于用该簇占据数算符加权的残量范数平方，故不依赖簇内基。单个轨道分数没有该性质。重复占据重复计数，各簇分数之和不能用作总概率。沿扫描先选取可连续追踪的整簇并集，再以同一空间重算全部点。若根数切开近邻簇，须扩大根集合。[固定轨道单重态扩展](../model.py)用 $M=0$ 上 $\ker S_+$ 恢复所有单重态。完整行列式基中，从 $M=0$ 到 $M=1$ 对每个 $S\ge1$ 的升阶系数均非零，故 $S_+$ 满行秩，其零空间恰为 $S=0$。

## 6　不改变自旋结构的多项式递推

为保留式 (4) 在耦合自旋下的证明，直接逼近物理空间上的谱函数。以下 $W>0$ 是所有体系与片段固定使用的能差半宽，$x=d/W\in[-1,1]$，$a=sW^2/2$，$c_k(a)=e^{-a}I_k(a)$。由 [Jacobi–Anger 展开](https://dlmf.nist.gov/10.35#E2)，取 $x=\cos\theta$ 有

$$
e^{-s d^2}=c_0(a)+2\sum_{k=1}^\infty(-1)^k c_k(a)T_{2k}(x).
$$

在 $x=0$ 取值为 1。将零点值减去上式，用 $2xT_{2j-1}=T_{2j}+T_{2j-2}$ 望远镜求和，得
$$
1-(-1)^k T_{2k}(x)=2x\sum_{j=1}^k(-1)^{j-1}T_{2j-1}(x).
$$
先截断外层 $k\le K_c$，再除以 $Wx$ 并延拓到零，得奇多项式
$$
p(Wx)=\frac4W\sum_{j=1}^{K_c}(-1)^{j-1}
\left(\sum_{k=j}^{K_c} c_k(a)\right)T_{2j-1}(x).
$$

由 $|T_j|\le1$ 及[修正贝塞尔递推式](https://dlmf.nist.gov/10.29#E1) $2kc_k=a(c_{k-1}-c_{k+1})$ 得一致余项界

$$
\epsilon_f\le\frac4W\sum_{k>K_c}kc_k(a)
=\frac{2a}W[c_{K_c}(a)+c_{K_c+1}(a)].
$$

同样，计算 $R$ 用偶多项式，将指数展开中的 $a$ 换成 $b=a/2$ 后截断，则
$$
\epsilon_R\le 2\sum_{k>K_c}c_k(b)
\le \frac{b}{K_c+1}[c_{K_c}(b)+c_{K_c+1}(b)].
$$
`kernel_tol` 在原子单位下分别限制核与残量因子的标量截断误差。对自伴的 $\mathcal L$，谱定理和矩阵范数不等式给出
$$
\|K_p-K\|_2\le\epsilon_f\|B\|_2\|B\|_F\le\epsilon_f\|B\|_F^2.
\tag{5}
$$
由本征值极小极大原理，每一排序能级变化至多是此界，能隙至多两倍。这个界相对于式 (1) 的 `full`，不包括浮点舍入、输入误差、有限 $s$ 或高阶物理误差。残量指数与能量多项式分别截断，所以第 2 节解释针对目标核，两个有限多项式间只要求逼近精度。

[实现](../polynomial.py)以 $B$ 为首项，用 $T_{j+1}=2(\mathcal L/W)T_j-T_{j-1}$ 同时累积奇偶两列。活性块以自旋分离的稀疏算子乘一组右端。Gershgorin 行界加外部位移并减模型能量后必须整体落在窗口内，否则拒绝。纯双外部激发保留直接标量核，因为活性态不变。该类在分离片段上仍按同一规则求值。窗口和系数不得按片段重新拟合。递推约需 $2K_c$ 次算子作用，临时向量数与阶数无关。宽谱下阶数可能很高。

## 7　共享收缩的误差如何单独检查

采用第 3 节单块增广记号。把未收缩的 $B$ 补零后，左上物理块的谱函数不变。写
$$
B_\perp=\bar B-Q\tilde B,\quad
\Lambda=\bar D Q-Q\tilde D,\quad
\tilde D=Q^\dagger\bar DQ.
$$
在 $A$ 的本征基中按第 $i$ 列比较。第一项为 $f_s(\bar D-e_i)B_{\perp,i}$。其余项涉及
$$
L_i=f_s(\bar D-e_i)Q-Q f_s(\tilde D-e_i).
$$
在 $\bar D,\tilde D$ 各自的本征基中有 $(L_i)_{rt}=f_s[z_r-e_i,\tilde z_t-e_i]\Lambda_{rt}$。由第 5 节的实轴导数界，$\|L_i\|_F\le s\|\Lambda\|_F$。先对列合并，再乘回源并厄米化，
$$
\|K_{\rm full}-K_{\rm shared}\|_2\le
\|\bar B\|_2\big[\sqrt{s}\|B_\perp\|_F+
 s\|\Lambda\|_F\|\tilde B\|_F\big].
\tag{6}
$$
各块上界可相加。与阻尼残量不同，两项分别测量源被丢掉的部分和投影子空间对零阶算符的不封闭性。若两项均为零，收缩与未收缩的二阶矩阵相同。式 (6) 通常较松。[单块程序](../response.py)和[构造算例](validation.json)分别给出界 1.9084 和实差 0.1096。分子生产循环尚未逐块累加此界。

## 8　重合能级处的方向导数

点号表示在任意可微正交基中的一条核坐标方向导数。只在取值点选 $D,A$ 的本征基，将 $\dot D,\dot A,\dot B$ 也变到该固定基。令 $Y=f_s(\mathcal L)B$。对 $\mathcal L^n$ 用乘积法则，得到 $\sum_{k=0}^{n-1}\mathcal L^k\dot{\mathcal L}\mathcal L^{n-1-k}$。在谱基中这正是 $x^n$ 的一阶差商乘 $\dot{\mathcal L}$。整函数幂级数在有界集上一致收敛且可逐项求导，代入 $\dot{\mathcal L}(X)=\dot D X-X\dot A$ 得

$$
\begin{aligned}
\dot Y_{ri}&=f_s(d_{ri})\dot B_{ri}
+\sum_t f_s[d_{ri},d_{ti}]\dot D_{rt}B_{ti}
-\sum_j f_s[d_{ri},d_{rj}] B_{rj}\dot A_{ji},\\
\dot H_{\rm eff}&=\dot A-\operatorname{Herm}(\dot B^\dagger Y+B^\dagger\dot Y).
\end{aligned}
\tag{7}
$$

这里不需要求本征矢导数。重合零节点处取 $f_s[0,0]=s$。在数值上交换节点使 $|u|\ge|v|$，由 $u f_s(u)-v f_s(v)=e^{-sv^2}-e^{-su^2}$ 得
$$
f_s[u,v]=\frac{s(u+v)e^{-sv^2}\operatorname{exprel}[-s(u+v)(u-v)]-f_s(v)}{u},\quad
\operatorname{exprel}(x)=\frac{e^x-1}{x}.
$$
当 $u=0$ 时取上述重合极限。指数参数非正，在 $u\approx v$ 时不必直接相减两个核。

投影情形先对 $M=QR_q$ 求导并左乘 $I-QQ^\dagger$。在该点选取水平规范 $Q^\dagger\dot Q=0$，有
$$
\dot Q=(I-QQ^\dagger)\dot M R_q^{-1},\quad
\dot{\tilde D}=Q^\dagger\dot{\bar D}Q+2\operatorname{Herm}(\dot Q^\dagger\bar DQ),\quad
\dot{\tilde B}=\dot Q^\dagger\bar B+Q^\dagger\dot{\bar B}.
$$
该 $\dot Q$ 只指定子空间运动。与具体 QR 基的导数之差是 $Q\Omega$，$\Omega^\dagger=-\Omega$，在式 (7) 中由外空间换基不变性抵消。固定参数时下半部分 $\dot M$ 为零，辅助块中的 $\dot A$ 和 $\dot\delta$ 仍须保留。闭壳和虚轨道块若出现简并，可在光滑轨道基中直接保留 Fock 矩阵及其非对角导数。

模型正交基 $\Phi$ 随核坐标运动，令 $\Gamma=\Phi^\dagger\dot\Phi$，$H_{\rm eff} V=V E$。投影到该模型内的绝热量满足
$$
G=V^\dagger\big(\dot H_{\rm eff}+[\Gamma,H_{\rm eff}]\big)V,\qquad
\dot E_i=G_{ii},\qquad
\langle\Phi V_i|\partial(\Phi V_j)\rangle=\frac{G_{ij}}{E_j-E_i}\quad(i\ne j).
$$
最后一式由对角化方程求导再加基的运动得到。换基 $\Phi\to\Phi U$ 时 $\Gamma\to U^\dagger\Gamma U+U^\dagger\dot U$，故交换子恰好抵消普通导数中的规范项。简并处仅用简并块的矩阵导数，禁用逆能隙。这里没有包含外部一阶态的导数和归一化项。完整多参考导数还涉及轨道与参考响应，参见 [Park 的 QD-NEVPT2 导数](https://doi.org/10.1021/acs.jctc.9b00919)和 [XMS-CASPT2 导数耦合](https://doi.org/10.1021/acs.jctc.7b00018)。

**独立验证。** [`check.py`](check.py)把 $\mathcal L$ 写成 $L=I\otimes D-A^T\otimes I$。矩阵指数
$$
\exp\begin{pmatrix}-sL^2&sL\\0&0\end{pmatrix}
$$
的右上块由幂级数等于 $f_s(L)$，包括零本征值。用整个指数的 Fréchet 导数验证式 (7)。投影变化由另一路极分解加中心差分验证。

[`h2.py`](h2.py)对真实分子的 H–H 伸缩独立构造方向导数。四个实 RHF 轨道写成 $\dot C_{\rm MO}=C_{\rm MO}U$ 的系数变化。重叠约束给 $U+U^T=-C_{\rm MO}^T\dot S_{\rm AO} C_{\rm MO}$。六个反对称自由度由全部非对角 $\dot F_{pq}^{\rm MO}=0$ 解出，其中 $F_{pq}^{\rm MO}=h_{pq}+2(pq|00)-(p0|0q)$。对每个指标加入轨道响应，核吸引、动能、重叠和双电子显式导数取自 AO 积分。若 $B_{\rm bra}=\langle\dot\chi|\chi\rangle$，则轨道联络为 $U+C_{\rm MO}^T B_{\rm bra}^T C_{\rm MO}$。在一 α 一 β 乘积基中将其提升为两项 Kronecker 和。三个活性单重态取完整、常数对称基，平均活性一体密度为单位阵。因而该例可解出所有必需响应，无需假设一般 CASSCF 轨道响应为零。

## 9　锥形交叉的局部定理与稳定性

设无自旋轨道耦合，在一个可缩邻域内使用光滑实轨道、固定算法和同自旋的光滑模型投影。要求目标两态与其余有效根保持非零间隔。由围住这两根的预解式轮廓积分，两态投影光滑。将中心两列投影到附近并作极分解得到局域光滑实正交基。在其中写
$$
H_2=h I+\tfrac12\begin{pmatrix}F_1&F_2\\ F_2&-F_1\end{pmatrix},
\qquad F=(H_{11}-H_{22},2H_{12}),\qquad E_+-E_-=\|F\|_2.
$$

若 $F(q_*)=0$ 且 $DF(q_*)$ 的秩为 2，隐函数定理给出余维 2 的局部交叉缝。在两个非零右奇异向量张成的平面内，以相应坐标 $u,v$ 表示位移。若二阶导数连续，则
$$
E_+-E_-=\sqrt{\sigma_1^2u^2+\sigma_2^2v^2}+O(u^2+v^2).
$$
反过来，两条独立的非零线性能隙主斜率要求秩为 2。零点处实基的光滑变换使 $DF$ 左乘一个正交矩阵，故奇异值不依赖选基。坐标度量必须相同，角度切片、笛卡尔坐标和质量加权坐标的斜率不可直接互换。

令 $F_1+iF_2=r e^{i\varphi}$，上态可取 $(\cos(\varphi/2),\sin(\varphi/2))^T$，下态取其正交补。小环上高阶余项小于线性项下界，可连续变形到可逆线性像，故绕数为 $\pm1$，两态分别变号。任意光滑单值、处处单射的实线性波函数提升也保持该符号。例如 $(\Phi+Q_{\rm ext}T)(I+T^T T)^{-1/2}$ 在外部实正交基与 $\Phi$ 正交时是等距提升。此结论不等于已经计算了外部态或其导数。只有变号而无斜率检验时，还可能是[三次劈裂](../audit/README.md)。

**何时能保证一个附近的交叉。** 在选定二维截面上取可逆矩阵 $J$。若半径 $r$ 的闭球内
$$
\sup\|DF-J\|_2\le L<\sigma_{\min}(J),\qquad
\|F(0)\|_2<r(\sigma_{\min}(J)-L),
$$
则 $q\mapsto q-J^{-1}F(q)$ 的 Lipschitz 常数小于 1，且将该球映入自身。压缩映射定理给唯一零点，最小奇异值至少为 $\sigma_{\min}(J)-L$。此为充分条件，离散计算没有给出整个闭球上导数的严格界。

**何时能保证绕数保持。** 两条曲线用同一光滑实基定向。若边界上 $\|\Delta F\|<\|F\|$，线性同伦避开原点，故绕数相同。逐段直线插值时，差向量范数的最大值不超过两端较大者。将其与原线段到原点的最小距离相比即可严格验证该段。[乙烯数值折线](../ethylene/ROBUST.md)对存储的浮点顶点转精确有理数执行了这个检验。若另有连续曲线二阶导数上界 $M$，网格步长 $h$ 下可再减去 $Mh^2/8$ 的线性插值误差。当前闭环只有离散证据。分子中零点存在、绝对位置正确和交叉处为最低能量这三个命题都不能从式 (3) 单独推出。
