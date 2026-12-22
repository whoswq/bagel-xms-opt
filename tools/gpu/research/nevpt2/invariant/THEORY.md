# 共同 Dyall 分区和自旋标量 Krylov 收缩

[英文稿](../../../../../papers/spin-scalar-dyall/spin-scalar-dyall.pdf)给出证明和数值检验。[二阶求解器](accelerated.py)与[三阶扩展](cubic/__init__.py)共用参考态、Dyall 算符和收缩空间。固定投影后，三阶在二阶有效哈密顿量上增加一次外部相互作用。二者需要分别比较精度和成本。

[Sharma、Jeanmairet 与 Alavi](https://doi.org/10.1063/1.4939752)已建立模型空间旋转不变的准简并 Dyall 微扰。这里考察有限收缩下的旋转协变、开壳层片段可加性、源降秩处的平滑性和导数。[早期共享收缩](HISTORY.md#共享收缩)及其[低自旋反例](audit/README.md)保留供复核。

## 有序外部指标与固定投影

令 $m$ 个等权同自旋 CAS 根组成正交列 $C$，要求 $H_{\rm act}C=CA$，其中 $A=C^\dagger H_{\rm act}C$。$\Phi$ 为加回双占轨道的模型列，$Q$ 取一、二体算符能直接到达的八个外部激发类。定义 $B=QH\Phi$，$D=Q(H_{\rm D}-E_{\rm core})Q$，$V=Q(H-H_{\rm D})Q$。$E_{\rm core}$ 含核排斥。所有根共用 $CC^\dagger/m$ 给出的闭壳和虚轨道 Fock 块及同一个相互作用活性哈密顿量。[完整分区](../../../../../papers/spin-scalar-dyall/model.tex)区分选定根和完整 CAS。

每类先排 $h$ 个空穴，再排 $p$ 个粒子。每个行列式按置换符号嵌入全部有序槽位，权重 $1/\sqrt{h!\,p!}$。第一槽的空间轨道 $\ell$ 与根指标一起作为列，所有自旋留在行内求和。令 $B_o$ 为重排后的源，$D_0$ 扣去第一槽的能量 $\omega_\ell$，$\bar A=I_{n_\ell}\otimes A$。在原子单位下构造

$$ Z_0=B_o,\qquad Z_{j+1}=D_0Z_j-Z_j\bar A,\qquad Z=[Z_0,\ldots,Z_{k-1}],\qquad \begin{pmatrix}Z\\ \eta I\end{pmatrix}=Q_c R . $$

上式下半块为整个列空间上的 $\eta I_{kn_\ell m}$。辅助行源为零，哈密顿量为 $I_k\otimes\bar A$。令 $Y$ 为 $Q_c$ 的物理行，$\mathcal P$ 将每个投影块乘以 $Y$ 后按原符号与归一化回投到物理行列式，故 $\|\mathcal P\|_2\le1$。各列对应的投影块为

$$ D_{c,\ell}=Q_c^\dagger\operatorname{diag}(D_0,I_k\otimes\bar A)Q_c+\omega_\ell I,\qquad B_c=\mathcal P^\dagger B,\qquad\mathcal L_c(T)=D_cT-TA . $$

$(2,2)$ 类的源正比于 $C$，直接使用物理空间与外部能差，三阶仍保留它和其他类的耦合。其余各类按 $(0,1),(0,2),(1,0),(2,0),(1,1),(1,2),(2,1)$ 顺序固定 $k=3,3,3,4,5,6,6$，$\eta=10^{-6}$。每个 $Z_j$ 按 $(1\,E_h)^{j+1}$ 无量纲化。[逐根薄 QR](performance/scaling/README.md)只消去零源且解耦的辅助方向。当物理行数为 $d$ 时，小矩阵维数可降到 $m\min(d,kn_\ell)$，无需奇异值截断。

## 二阶能量与三阶修正

定义 $f_t(x)=(1-e^{-tx^2})/x$，$f_t(0)=0$，本组分子试验固定 $s=100\,E_h^{-2}$。写 $\operatorname{Herm}(M)=(M+M^\dagger)/2$，

$$ T_c=-f_s(\mathcal L_c)B_c,\qquad H_{\rm eff}^{(2)}=E_{\rm core}I+A+\operatorname{Herm}(B_c^\dagger T_c). $$

$$ X=-\mathcal P f_{s/2}(\mathcal L_c)B_c,\qquad K_3=X^\dagger V X,\qquad H_{\rm eff}=H_{\rm eff}^{(2)}+K_3 . $$

[酉变换推导](../../../../../papers/spin-scalar-dyall/cubic.tex)在物理积分处固定投影，再按耦合参数展开。$2f_{s/2}(x)-xf_{s/2}(x)^2=f_s(x)$ 决定对角元，模型内的反厄米生成元消除非对角二阶差异。有限阻尼仍留下 $e^{-s\mathcal L_c^2/2}B_c$，改变二阶的非对角生成元也可能改变三阶系数。这里的三阶特指所给变换的模型块。无收缩、无共振且 $s\to\infty$ 时回到无阻尼表达式。

## 结论的条件

- **旋转和平滑性**。模型根旋转 $C\to CU$ 使两个有效哈密顿量均按 $U^\dagger H_{\rm eff} U$ 变换。各轨道子空间内的正交变换保持物理结果。固定正 $\eta$ 保证增广矩阵满列秩。局部可微性还要求固定阶数、光滑的轨道解和孤立的参考子空间。轨道解切换仍会破坏平滑性。
- **片段可加性**。非相互作用片段必须保留全部局域根对、相同局域 Fock 块和收缩参数。旁观片段能量在递推及增广投影中分别抵消。所有自旋通道一起求内积，所得块在磁分量上正比于单位矩阵，故可在耦合到给定总自旋后相加。见[完整证明](../../../../../papers/spin-scalar-dyall/separation.tex)。
- **误差与共振**。[有限阶误差界](../../../../../papers/spin-scalar-dyall/bounds.tex)比较同一 $s$ 下的收缩与非收缩结果。有限基下联合取 $k\to\infty$ 和 $\eta\to0$ 可恢复后者。该界不保证固定 $\eta$ 的单调性，也不约束对 FCI 的误差。$|f_s(x)|\le\sqrt s$ 避免数值发散，真实外部共振仍需检查[模型空间和受阻尼权重](scalar/README.md)。
- **导数与交点**。令 $T=\mathcal P T_c$，$W=(\Phi+T)(I+T^\dagger T)^{-1/2}$，$\Gamma=W^\dagger\dot W$。在对角化矩阵 $U$ 下，$N=U^\dagger(\dot H_{\rm eff}+[\Gamma,H_{\rm eff}])U$ 的对角元给梯度，非简并态间的 $N_{ij}/(E_j-E_i)$ 给该归一化一阶电子态的导数耦合。三阶更新能量和混合矩阵，仍使用同一阶外部波函数。实二态简并处只检查 $(N_{11}-N_{22},2N_{12})$ 对位移的映射是否满秩。见[响应推导](../../../../../papers/spin-scalar-dyall/response.tex)与[伴随验证](analytic/adjoint/README.md)。

[逐步推导](scalar/DERIVATION.md) · [实现和数值验证](cubic/README.md) · [早期理论与诊断](HISTORY.md#模型空间和分母)
