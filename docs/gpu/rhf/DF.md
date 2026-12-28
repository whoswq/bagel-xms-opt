# 密度拟合与积分交接

[积分核](../../../src/integral/cuda/integrals.cu) 按壳块构建度量 $M_{PQ}=(P|Q)$ 与原始三中心积分 $B_{P,\mu\nu}$。[Rys 表](../../../src/integral/cuda/tables.py) 在构建时生成。实基的 AO 对对称，$n$ 个 AO 只需 $p=n(n+1)/2$ 列，辅助维数 $q$。原始三角存储为 $8qp$ 字节。

## 角动量范围与核验

球谐主基支持 s 至 g，辅助基支持 s 至 i。单电子重叠、动能和核吸引使用主基，限无外场、点核、全电子模型。度量使用两个辅助壳，三中心积分及其一阶导数使用两个主基壳和一个辅助壳。$(gg|i)$ 的角动量总和为 14，一阶导数提高到 15，两者都需要 8 个 Rys 根。

单电子积分按壳对生成模板。三中心积分保留主基至 f、辅助基至 g 的展开模板，度量也保留已有模板。[高角动量核](../../../src/integral/cuda/high_rys.cuh)用一个线程块处理一个收缩壳组。线程共享三个方向的矩，按 BAGEL 球谐变换的非零系数分量累加。对三个中心的导数先求两个主基中心的笛卡尔导数，再用平移不变性恢复辅助中心贡献。能量积分保留原始基元筛选，导数与主机 GradBatch 一致，关闭基元筛选。

主机控制的 DF 生成面板需要容纳最长的主基三角壳行。直接计算时单个辅助壳不可拆分，一个 i 壳需要 13 行。预算不足时保留容量检查。超出角动量范围可显式关闭设备积分并使用主机积分与 GPU J/K，须同时关闭流水线和驻留迭代。三中心导数超出支持范围或分块预算时沿用主机回退。

以[六氨合钴(III)](../../../examples/active_guess/co_nh3_6_sa7.json)的前两块输入检查 RHF。沿用[开发环境](../DEVELOPMENT.md)，在仓库根目录执行。第一组以 `auto` 核对 S、T、V、度量、原始三中心积分和相同初猜密度的 J/K/F，以 `jk` 单独核对主机积分下的设备收缩。第二组核对驻留迭代的收敛能量。

```bash
work=$(mktemp -d "$BAGEL_WORK/.local/experiments/g-shell.XXXXXXXX")
lock="$BAGEL_WORK/.gpu${CUDA_VISIBLE_DEVICES:?}.lock"
python3 -c 'import json,sys; print(json.dumps(dict(bagel=json.load(sys.stdin)["bagel"][:2])))' \
  < examples/active_guess/co_nh3_6_sa7.json > "$work/rhf.json"
flock "$lock" python3 -B tools/gpu/benchmark.py "$BAGEL_GPU_BINARY" "$work/rhf.json" \
  "$work/verify" --repeat 1 --precision fp64 --verify --modes auto jk
flock "$lock" python3 -B tools/gpu/benchmark.py "$BAGEL_GPU_BINARY" "$work/rhf.json" \
  "$work/resident" --repeat 1 --precision fp64 --modes resident
```

判读时分开看原始积分、白化后的算符与收敛能量。此例在默认设置下的 S、T、V、度量和原始三中心积分通过核验。主机与设备各自计算度量时，非驻留 J、F 通过，K 超出相对误差限值，驻留 FP64 的能量差也超出 $10^{-9}$ Eh。`jk` 共用主机度量与三中心积分，只检验收缩。用下述 Cholesky 分解和奇异值分解独立白化后，非驻留的八项矩阵检查和能量差均达标。

[三中心一阶导数核验](../../../tools/gpu/check_df_gradient.cc)覆盖全部 105 种壳层角动量组合，以无筛选的主机 Rys 结果为对照。范围限于该积分项，未在此例核验单电子和度量导数、完整分子梯度或非绝热耦合。

## 全秩度量的可选逆平方根

普通 CPU 计算沿用 `standard`。在主机控制迭代、关闭流水线并使用设备积分时，默认选用 `chol_svd`，同一作业内的独立主机核验也使用该选项。显式设置 `molecule.df_metric="standard"` 可复核原路径。选择 `chol_svd` 时，[主机 DF](../../../src/wfn/geometry.cc) 和[非驻留 CUDA DF](../../../src/scf/hf/cuda/rhf_cuda.cc) 各自在主机上对自己的库仑度量求[对称逆平方根](../../../src/df/df.cc)。在 `gpu.integrals=true` 下，设备仍生成全部单电子、两中心和三中心积分。该选项用于单进程实数分子 DF，要求关闭 `molecule.cfmm`、`gpu.pipeline` 和 `gpu.resident_scf`。它随当前分子块生成积分，未写入参考态归档。

先按原算法判断保留秩并保存原逆平方根。若 $M$ 满秩，再作 Cholesky 分解 $M=CC^T$ 和奇异值分解 $C=U\Sigma V^T$，得到 $W=U\Sigma^{-1}U^T$。这样对 $C$ 求谱时，二范数条件数为 $\sqrt{\kappa_2(M)}$。工作区预算包含两份额外方阵、奇异值及 LAPACK 工作数组。

若原算法判定降秩，继续使用原投影。若最小奇异值的平方不超过原截断值加 $64\epsilon\max(1,\|M\|_F)$，保留原算法结果。多进程、预算不足、分解失败或候选结果非有限时同样回退。`DF_METRIC` 的 `source` 表示度量的生成端，`method` 和 `reason` 给出采用的方法和回退原因。两端核验时分别检查这条记录。[独立主机检查](../../../tools/gpu/check_coulomb_metric.cc)链接同一构建的 `libbagel`，覆盖逆平方根、降秩、截断边界和低预算。

实数 [Matrix::inverse_half](../../../src/util/math/matrix.cc) 仅保留严格大于阈值的本征值。等于阈值的方向同时置零并计入降秩，使非驻留 DF 能复用主机投影，`tildex` 也能按实际秩选取列。此规则在标准路径和可选路径的预算回退中一致。

沿用上文的 `work`、`lock` 和 RHF 输入，分别在 CPU 和非驻留 CUDA 上启用同一选项。

```bash
python3 -c 'import json,sys; d=json.load(sys.stdin); d["bagel"][0]["df_metric"]="chol_svd"; print(json.dumps(d))' \
  < "$work/rhf.json" > "$work/chol_svd.json"
flock "$lock" python3 -B tools/gpu/benchmark.py "$BAGEL_GPU_BINARY" "$work/chol_svd.json" \
  "$work/chol_svd" --repeat 1 --precision fp64 --verify --modes auto
```

## 白化与数值检查

在保留子空间中，白化算符满足 $W^TW=M^+$。白化后的三中心积分 $L=WB$ 给出四指标积分 $L^TL$。度量分解为 $O(q^3)$，全秩白化为 $O(q^2p)$。RHF 各步都复用 $L$，所以末期提高交换精度无法消除准备阶段的白化误差。

固定初始密度，依次比较原始 $M$ 和 $B$、保留秩以及 J、K、F。白化基的正交旋转不改变 Gram 矩阵。两端共用一份 $W$ 只能隔离后续收缩的差异，最终核验需让两端各自白化。对全秩度量，用原始 $M$ 检查 $\lVert WMW^T-I\rVert_F/\sqrt q$。若把 $M$ 换成浮点 Cholesky 因子重构的 $CC^T$，就漏掉了 $W(M-CC^T)W^T$。小本征值方向可放大这部分误差。白化缺陷和 K 的误差取决于不同的矩阵，必须分别报告。

### 驻留流水线的默认白化

`fast` 和 `accurate` 默认使用 `gpu.whitening="auto"`。[设备求解器](../../../src/df/cuda/df_jk.cu)保留原始双精度 $M$，先以 DPOTRF 和 DTRSM 构造下三角 $W=L^{-1}$。用 [Ozaki II 20 模](../../../src/df/cuda/metric_subspace.cuh)计算 $E=W(MW^T)-I$，按两个三角的全部元素计算 $\lVert E\rVert_F/\sqrt q$。超过 $10^{-12}$ 时，取下三角 $T$，其中 $T_{ii}=E_{ii}/2$，$i>j$ 时 $T_{ij}=E_{ji}$。在精确算术下 $T+T^T=E$。用 20 模更新 $W\leftarrow(I-T)W$ 并复核，保持三角结构并消去一阶误差。最后用 20 模将 $W$ 作用到三中心面板。

仅当 $\lVert E\rVert_F<1$ 且下式右侧超过原本征值截断加 $64\epsilon\max(1,\lVert M\rVert_F)$ 时，允许按满秩处理。

$$
\lambda_{\min}(M)\ge\frac{1-\lVert E\rVert_F}{\lVert W\rVert_F^2}
$$

这由 $M=W^{-1}(I+E)W^{-T}$ 得出。实际采用计算残差加安全边际，可能拒绝部分满秩矩阵。分解未成功、下界不足、精度异常、三次更新仍超限或试算预算不足时，从保存的原始度量恢复谱路径。非法设备状态和库调用错误继续报错。显式设置 `gpu.whitening="spectral"` 可在这两档跳过试算。`fp64` 保留原生双精度路径。

从 `CUDA_CHOLESKY` 核对秩、修正次数、初末缺陷、模数、下界和安全边际。回退记录为 `CUDA_CHOLESKY_FALLBACK`。开启剖析后从 `CUDA_METRIC` 读取最终方法和时间。原有 `CUDA_CAS_SPECTRAL` 标签用于两种左白化的积分交接，不指明分解方法。

### 保留子空间的谱白化

[谱白化](../../../src/df/cuda/metric.cuh)用于降秩、无法确认满秩或明确指定的情况。FP64 对角化 $M$ 后，只保留特征值严格高于截断值的 $r$ 个方向。初始 $W=DV^T$ 中，$V$ 是特征向量矩阵，$D$ 的对角元在保留方向上为 $\lambda_i^{-1/2}$，其余为零。以 $P$ 表示这些方向的对角投影，[20 模乘积](../../../src/df/cuda/metric_subspace.cuh)计算缺陷 $E=WMW^T-P$。若 $\|E\|_F/\sqrt r>10^{-12}$，在保留子空间中按 $W\leftarrow(I-E/2)W$ 修正，再用原始 $M$ 复核。最多修正三次，无保留方向、缺陷非有限、$\|E\|_F\ge1$ 或复核仍超限时停止并报错。

投影先用 20 模计算 $V^TB$，再按行缩放，工作区不足时用补偿乘积完成剩余列。`fp64` 用对称逆平方根和原生双精度乘法。`CUDA_SPECTRAL` 记录保留秩、修正次数、初末缺陷和白化模数。这个检查只约束给定度量与保留空间。比较不同白化方法时要固定 $M$、$B$、截断值与轨道，核对 $L^TL$ 或同一密度的 J/K，辅助空间旋转可改变 $L$ 的单个元素。

## 收缩与交接

[DF 后端](../../../src/df/cuda/df_jk.cu) 对称压缩下按重数收缩 $J=L^T(LD)$，代价 $O(qn^2)$。交换由 $L_PC_o$ 的 Gram 构建，代价 $O(qn^2n_o)$。`df_storage` 可选 `auto`、`dense`、`packed`、`stream` 或 `direct`。[流水线](../../../src/df/cuda/pipeline.cuh) 让生成、白化、传输和计算分批重叠，要求设备积分、兼容布局且关闭验证。

[驻留迭代](FLOW.md)切换精度时，DF 后端保留 $L$，清除旧交换编码和缩放因子，即使初猜与占据轨道同秩也重新规划。半变换与交换 Gram 共用迭代模数。

[ResidentDF::take](../../../src/df/cuda/resident_df.h) 只交付一次[设备缓冲](../../../src/df/cuda/cas_lease.h)。设备、几何与拟合基、维度、映射、布局及所有者必须有效。相邻的 GPU CASSCF 能量作业在预算和布局允许时默认复用左白化三角，以 $(WB,I)$ 交接，避免重复白化。显式要求 `fp64` 的 CASSCF 不接收这种左白化表示。

解析导数的 Z 方程和积分导数需要原始主机 AO 数据。RHF 采用左白化时，[主机 DF](../../../src/df/deferred_df.h) 另行保留 $(B,M^{-1/2})$ 供 CASSCF 和导数使用，不能把 $WB$ 与原始度量交叉使用。此时单独能量与解析导数内的 CASSCF 可能使用不同白化结果。原生 FP64 路径的原始三角和主机 AO 可共享同一对称逆平方根。设备缓冲由最后一个消费者释放。
