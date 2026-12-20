# 轨道曲率计算与复查

[结果与解释](README.md)采用自洽轨道优化器之外独立实现的 CI 对角化和角 Hessian。研究对象为等权 SA2 的实轨道旋转，不涉及核坐标、复轨道、激发态单独优化或自旋对称性破缺。

## 目标函数与冗余方向

记 $C$ 为 $S$ 正交的完整 MO 矩阵，以 $C(t)=C\exp(tK)$ 旋转。$K$ 是反对称实矩阵，非冗余下三角元组成单位范数向量 $y$。转角 $t$ 以 rad 计，曲率指 $\mathrm d^2 E_{\rm SA}/\mathrm dt^2$。闭壳、活性和虚轨道各自内部的旋转为冗余自由度，去掉它们得到

$$ 84\times8+84\times686+8\times686=63784. $$

重新求解 CI 后，内部活性旋转不改变能量。固定 CI 系数时则未必如此。[validate.py](validate.py) 单独在两个活性轨道之间旋转 0.01 rad 验证这一点。离散点群相关的不同取向之间不存在由该离散操作保证的连续平坦方向。

[project.py](project.py) 读取 `snapshots/final.mo`，前 84 列为双占据，之后 8 列为活性轨道。闭壳部分只需保留其张成的空间，活性轨道保留原列以便对照 CI 系数。用 $S=R^\mathsf T R$ 在 $RC$ 中作 QR，再解三角方程恢复完整 MO。原始 92 列的 $\max |(RC)^\mathsf T RC-I|$ 为 $5.5\times10^{-13}$ 至 $8.8\times10^{-13}$。对全轨道停点位移另以 QR 重新正交化复查。

## 单重态 CI 与响应项

使用原 BAGEL 的 CSF 表及轨道顺序，在 [singlet.py](singlet.py) 中用稀疏激发算符显式生成 1764 阶实对称 CI 矩阵。$E_{ij}$ 为对自旋求和的单电子激发算符，$v_{ijkl}=(ij|kl)$ 取化学家记号。$f^c$ 为包含闭壳双占轨道贡献的单电子矩阵。活性哈密顿量为

$$ H=\sum_{ij}\left(f^c_{ij}-\tfrac12\sum_k v_{ikkj}\right)E_{ij} +\tfrac12\sum_{ijkl}v_{ijkl}E_{ij}E_{kl}. $$

设 $Hc_i=e_ic_i$，$E_{\rm SA}=E_{\rm core}+(e_0+e_1)/2$。对非冗余坐标 $x$ 定义 $B^{(i)}_{mx}=c_m^\mathsf T(\partial_xH)c_i$。求导时使用中心点的完整 CI 谱。两根等权，内部 $0\leftrightarrow1$ 混合项互相抵消。闭壳标量项对不同根的耦合为零。固定 CI 与松弛 CI 曲率的关系为

$$ \mathcal H^{\rm rel}_{xy}=\mathcal H^{\rm fix}_{xy} -\sum_{i=0}^1\sum_{m=2}^{1763} \frac{B^{(i)}_{mx}B^{(i)}_{my}}{e_m-e_i}. $$

松弛项为半负定，固定 CI 正曲率本身不足以排除轨道不稳定。位移时在新轨道中重新建立活性积分，每个测试点求最低三个单重根并检查残差与根间隔。

## 三级检查

1. [显式子空间](curvature.py)以全部终态的活性轨道、各自最近四个接受步的活性轨道和 CPU 谱补偿 RHF 前线轨道作为候选，分别投影到闭壳与虚空间。保留 28 个闭壳和 32 个虚轨道，另 56 个双占轨道的积分贡献吸收到常数和有效单电子项。全部 $28\times8+28\times32+8\times32=1376$ 个旋转方向显式对角化。每个终点分别取自身的最低松弛模式。
2. [全空间作用](full.py)对每个终点从上述模式分别启动 36 步预条件子空间搜索。令 $O$ 表示闭壳及活性 MO，$D,\Gamma$ 表示二者的自旋求和态平均密度矩阵。约定 $E=h:D+\frac12v:\Gamma$，双电子密度在各指标对内对称化。对 DF 面板 $L_P$ 定义 $G_P=\Gamma:(O^\mathsf T L_P O)$ 和 $F=hOD+\sum_P L_PO G_P$。对 $\delta O=(CK)_{\rm occ}$ 作乘积求导，得到
   $$
   \delta F=h\,\delta O\,D+\sum_P L_P(\delta O\,G_P+O\,\delta G_P).
   $$
   固定 CI 二阶方向导数为 $2\langle\delta O,\delta F\rangle+2\langle(CK^2)_{\rm occ},F\rangle$。另加上完整 CI 响应项。上述路径没有形成完整的 63,784 阶方阵。初筛达到步数限制时各自的残差为 $4.89\times10^{-5}$ 至 $2.04\times10^{-3}$，这些初筛值没有全部达到本征收敛。
3. [代表解精化](refine.py)另行构造完整的 $8(84+686)=6160$ 阶活性旋转块作为预条件。其最低两个本征向量以及两条独立随机 Krylov 序列组成初始搜索空间，分别从全空间和纯闭壳–虚轨道块用种子 20261220 生成随机起点。再用全部轨道方向的预条件残差扩张，停止条件为 $\|\mathcal H^{\rm rel}y-\kappa y\|_2\le10^{-7}$。初筛与精化的起始子空间不同。收敛的 Ritz 对保证在残差量级内有附近的特征值，不能保证找到了全谱最小值。

代表解取原本就用 CPU 谱补偿积分的 C、D。将这两条低曲率模式经分子对称旋转及各轨道块的正交极分解映射到同一分支的其余终点。对应的轨道变换使用闭壳与活性空间总投影最大的几何操作。选择波函数匹配时则以两个对角重叠的平方和为准。

## 位移检验与误差尺度

对显式子空间用 $h=0.01,0.005,0.0025$，全空间用 $h=0.02,0.01,0.005$。所有步长单位为 rad。对每个 $h$ 分别计算

$$ k(h)=\frac{E(+h)+E(-h)-2E(0)}{h^2},\qquad k_{\rm ext}=\frac{4k(h/2)-k(h)}{3}. $$

全空间模式的虚–虚块为零，因而 92 个占据轨道与 $K_{\rm vo}$ 的列空间共同构成不变子空间。只在此空间内指数化可精确计算位移。每次独立重建闭壳标量项与活性哈密顿量。全空间零位移重建的能量噪声低于 $1.5\times10^{-12}$ Eh，中心差分会放大该噪声。外推以两个最小步长计算。解析和有限差分之间的偏差是导数诊断量，最终能量仍按项目的绝对误差标准验收。

[displacement.py](displacement.py) 对 D 组完整轨道框架做块内正交对齐。直接计算 $C_{\rm CPU}^\mathsf T S C_{\rm GPU}$ 时，含弥散虚轨道的完整框架正交缺陷 Frobenius 范数约为 $6\times10^{-9}$。先在 Cholesky 坐标中分别做 QR，可把缺陷降至 $6.1\times10^{-14}$ 以下。两种方法所得转角向量相差 $8.87\times10^{-12}$。位移对能隙的一阶贡献为 $c_1^\mathsf T\delta Hc_1-c_0^\mathsf T\delta Hc_0$。共同的闭壳能量变化抵消。该线性化只用于非常接近的 D 组终点。

## 复算

原始工作目录为 `/home/cbwang/bagel-opt-gpu/stability-1220`，大矩阵与二进制留在集群。集群沿用已构建静态库增量链接，具体链接记录在该目录的 `link.sh`。独立复算需要完成 CUDA 构建的 BAGEL、libcrypto、NumPy 和 SciPy。计算阶段只启用 CPU。`src` 为本目录绝对路径，`study` 为完整的 [ABCD 目录](../abcd/README.md)，`out` 指向一个新目录，`table` 为同一份 `cas8.bgcsf`。所有路径用绝对路径。线程与绑核配置在运行脚本外设置，原测量使用物理核 0–7，NumPy 2.5.5、SciPy 1.18.1。

```bash
set -e
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
bash "$src/build.sh" "$CUDA_BUILD" "$out"
cd "$out"
taskset -c 0-7 ./export "$study/cpu/C/input.json" >export.log 2>&1
grep 'STABILITY_EXPORT ok' export.log
labels=(cpu-A cpu-D cpu-C gpu-D cpu-B gpu-A gpu-B gpu-C)
taskset -c 0-7 python3 -B "$src/project.py" "$study" projection
taskset -c 0-7 python3 -B "$src/solve.py" "$table" projection all
taskset -c 0-7 python3 -B "$src/full.py" "$table" projection all full "${labels[@]}" --maxiter 36
taskset -c 0-7 python3 -B "$src/refine.py" "$table" projection refined cpu-C cpu-D --tol 1e-7 --maxiter 42
taskset -c 0-7 python3 -B "$src/validate.py" "$table" projection full refined "$study" validation "${labels[@]}"
export OPENBLAS_NUM_THREADS=1
python3 -B "$src/symmetry.py" "$study" H.bin >symmetry.json
python3 -B "$src/collect.py" "$out" "$study" >results.json
python3 -B "$src/displacement.py" "$out" "$study" >displacement.json
python3 -B "$src/test_curvature.py" "$table"
```

[小型合成检查](test_curvature.py)独立比较活性子块与显式 Hessian、任意方向的固定和松弛曲率、梯度及内部活性旋转。它可脱离 TPE 原始数据单独运行。
