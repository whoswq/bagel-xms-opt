# 密度拟合与积分交接

[积分核](../../../src/integral/cuda/integrals.cu) 按壳块构建度量 $M_{PQ}=(P|Q)$ 与原始三中心积分 $B_{P,\mu\nu}$。[Rys 表](../../../src/integral/cuda/tables.py) 在构建时生成。实基的 AO 对对称，$n$ 个 AO 只需 $p=n(n+1)/2$ 列，辅助维数 $q$。原始三角存储为 $8qp$ 字节。

[度量处理](../../../src/df/cuda/metric.cuh) 在保留子空间中构造 $W^TW=M^+$。对称逆平方根或谱分解左投影得到 $L=WB$，对应四指标积分 $L^TL$。度量分解为 $O(q^3)$，全秩白化为 $O(q^2p)$。`metric_inverse` 可按构建选择 `cpu`、`fp64`、`ozaki2`、`ozaki2_gemm`、`spectral` 或 `projected_cholesky`。保留筛选映射和有效秩，投影 Cholesky 不参与原始三角交接。

[DF 后端](../../../src/df/cuda/df_jk.cu) 对称压缩下按重数收缩 $J=L^T(LD)$，代价 $O(qn^2)$。交换由 $L_PC_o$ 的 Gram 构建，代价 $O(qn^2n_o)$。`df_storage` 可选 `auto`、`dense`、`packed`、`stream` 或 `direct`。[流水线](../../../src/df/cuda/pipeline.cuh) 让生成、白化、传输和计算分批重叠，要求设备积分、兼容布局且关闭验证。

[ResidentDF::take](../../../src/df/cuda/resident_df.h) 只交付一次[设备缓冲](../../../src/df/cuda/cas_lease.h)。设备、几何与拟合基、维度、映射、布局及所有者必须有效。原始 $B$ 搭配原度量，谱表示 $WB$ 搭配单位度量，禁止重复白化。谱交接必须显式选择，导数还需原始主机 AO 时保留兼容表示。[延迟构造](../../../src/df/deferred_df.h) 和设备复用独立判断，设备缓冲由最后一个消费者释放。
