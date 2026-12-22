# SC-NEVPT2 三阶和四阶图的代码生成

[生成器](generate.py)将 [compute_abcd](../../../src/pt2/nevpt2/nevpt2_mat.cpp) 中 `amat3`、`amat3t` 的双电子积分收缩写入 [projected.h](../../../src/pt2/nevpt2/projected.h) 的 `add_two_electron`。它同时处理 `e`、`f` 两层循环，包括三个自旋求和产生的 Kronecker δ 项。外层的 Fock 项仍由调用方计算。

## 何时六项可以共用一个投影

令 $n$ 为活性轨道数，$I$ 遍历给定自旋空间的完整行列式或组态态函数。$B$ 的列是作用在同一实参考态上的正规序双激发。$V$ 使用 `ints2_` 的物理学家顺序。按 [FCI 的实现](../../../src/ci/fci/fci_rdm.cc) 分块构造

$$Z_{I,ac}=\sum_{def} V_{de,fa} B_{I,\{df,ec\}},\qquad G=B^{\mathsf T}Z.$$

轨道对 $(d,f)$ 的编号为 $d+nf$。两个轨道对按上三角行序压成一个编号。令 $X(p,q,r,s,a,c)$ 表示 $G$ 中行 $\{qp,sr\}$、列 $a+nc$ 的元素，所有矩阵按列存储。输出轴从最快到最慢依次为 $(q,r,p,a,s,c)=(a',b',c',a,b,c)$。

若 $V_{de,fa}=V_{fa,de}$，六项可共用一次投影，调用时取 `dual=false`。若 DF 的活性轨道对存在数值不对称，使用 `dual=true`。此时只要求电子交换关系 $V_{de,fa}=V_{ed,af}$。调用方以 $V_{fa,de}$ 为权重构造第二个投影 $G_t$，在同一缓冲内紧跟 $G$，偏移为 $n^4(n^2+1)/2$ 个双精度数。生成器为三项读取 $G_t$，其他三项读取 $G$，并在低阶项中保留积分的原始方向。

1. 将每个四阶算符乘积展开为正规序的四阶 RDM 和低阶修正。只有实数同态的正规序 RDM 可以同时使用轨道对置换和左右转置。对原始算符乘积直接交换轨道对会漏掉对易子。
2. 在每一项中寻找可移到右侧的 $(df,ec)$ 两对指标。六项的最高阶部分通过投影的不同排列读取。通过[共用 Wick 展开](../mrpt/algebra.py)推导两个正规序双激发相乘产生的六项修正，按与投影相同的方向收缩。这里需要双电子积分权重，不能使用 `rdm34f` 的单电子 Fock 权重。
3. 合并 δ 对应的读写指标，保留输出对角限制。将低阶收缩按张量对称性和哑指标改名归类。

这种投影沿用[在 CASCI 空间插入恒等算符的思路](https://doi.org/10.1063/5.0072129)。这里的具体指标映射针对 BAGEL 实数、同态、强收缩能量，未覆盖复数、跃迁密度或截断组态空间。

## 将三阶和四阶图一起化简

原来的两个输出各有六个自由指标，每个元素都要对 $d,e$ 求和，分别需要 $n^8$ 次乘加。把三阶空穴项写成

$$ S_{pqrsde}=2\delta_{rs}A_{pqde}-A_{pqsrde}, $$

其中 $A$ 表示原代码的 `ardm2` 和 `ardm3`。生成器把这一项和三阶粒子项连同四阶投影的低阶修正一起展开。两个 $n^8$ 收缩都可复用已有乘积，只增加一组 $n^6$ 收缩。另将积分迹与二阶密度的外积移入投影写回。三个消费者各算一次乘积，可省去一遍六指标暂存和随后的读取。计入这两次重复乘法后，每种投影相比分开计算减少 $2n^8-3n^6$ 次乘加。

单投影有 18 组低阶项，双投影有 22 组，其中 17 组共用代码。每种投影包含一组融合的外积。其余乘积根据密度的物理存储顺序分配矩阵行和求和指标。生成器确定连续区段、积分转置方向和输出置换。矩阵布局吻合时直接调用 BLAS，否则只打包当前行块。线程间共享 $n^6+n^4+n^2$ 个双精度数，分别存放乘积、积分重排和迹。每个线程另用一个打包缓冲。按每核 L2 容量的一半估算块高，至少容纳一个连续区段及其完整求和维，所有线程的打包空间总和最多为 $n^6$ 个双精度数。

### CPU 编译参数

默认构建直接使用生成头文件。Linux 运行时读取 L2 容量，查询不可用时按 256 KiB 估计。每块的乘加次数不超过 4096 时走标量循环。可在目标机用与正式构建相同的 LP64 BLAS 编译[可选探测程序](probe.cc)，再把标准输出的两个定义加入编译 NEVPT2 的 `CXXFLAGS`。

```bash
c++ -std=c++11 -O2 tools/sequant_pass/nevpt2/probe.cc -lblas -o /tmp/nevpt2-probe
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/nevpt2-probe
```

`BAGEL_NEVPT2_L2_BYTES` 指定目标机的 L2 字节数。`BAGEL_NEVPT2_GEMM_LATENCY_MACS` 把单线程 DGEMM 的调用开销折算为乘加次数。探测程序取九轮计时中位数，用一阶和 128 阶方阵估计启动时间与吞吐量。这是选路估计，换库后应复测。设置为 0 时所有非空收缩块都调用 DGEMM。投影与外积的融合不受该值影响。

### GPU 编译参数

[单卡探测程序](probe_gpu.cu)用 CUDA 事件测量空内核与 1024 阶 DGEMM 的耗时，取七轮中位数。可在目标机器的独占时段编译并运行，将标准输出追加到 `NVCCFLAGS`，重新编译 NEVPT2 的 CUDA 对象文件。

```bash
nvcc -std=c++14 -O3 -arch=native -I. tools/sequant_pass/nevpt2/probe_gpu.cu -lcublas -o /tmp/nevpt2-probe-gpu
CUDA_VISIBLE_DEVICES=0 /tmp/nevpt2-probe-gpu
```

`BAGEL_NEVPT2_THREADS` 根据共享内存选择[外部收缩](../../../src/pt2/nevpt2/cuda/external.cu)的线程块大小。启用 GEMMul8 时，[Ozaki II 调度](../../../src/pt2/nevpt2/cuda/ozaki.cuh)核对运行设备的 L2、流式多处理器数量和总显存。三项均匹配才用探测到的启动开销估计最小试算量。运行时仍要检查可用显存。此探测只为 GPU 的矩阵乘与归约提供参数，活性空间 `add_two_electron` 在 CPU 上执行。

## 复现

从仓库根目录运行以下命令。第一条重新生成头文件。只检查现有代码时从第二条开始。

```bash
python3 -B tools/sequant_pass/nevpt2/generate.py
python3 -B tools/sequant_pass/nevpt2/generate.py --check
python3 -B tools/sequant_pass/nevpt2/generate.py --cost 12 226512
env -u OMP_NUM_THREADS OPENBLAS_NUM_THREADS=1 python3 -B tools/sequant_pass/nevpt2/test_projected.py -v
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -B tools/sequant_pass/nevpt2/test_projected.py -v
```

`--cost` 输入活性轨道数和组态行数，打印收缩次数及中间数组容量。可用 `--threads` 和 `--l2-bytes` 指定参与计算的线程数与缓存容量。以 RPSB6 的 226512 个 CSF 为例，保持行数相同，完整双激发 Gram 的上三角需要 12.345 万亿次乘加。双投影的积分加权和 Gram 分别需要 1127.27 亿与 6810.58 亿次乘加。三阶图与四阶图低阶修正的乘加次数由 33.83 亿降至 25.32 亿。此处省略组态行生成、三阶密度构造、积分迹加法、重排与写回。

测试需要 NumPy、LP64 BLAS 和支持 C++11 的编译器，可用 `CXX` 指定。设置 `OMP_NUM_THREADS` 时测试启用 OpenMP。测试在临时目录构建独立的 C++ 内核，用固定电子数空间内显式产生、湮灭算符构成的矩阵积作为参考。七组对称输入含 1 至 6 个轨道，覆盖四阶正规序密度为零和非零的情形。另用六组非对称 DF 因子验证双投影。两个目标矩阵预填非零值以核查累加语义。再用五轨道双投影分别强制标量和 DGEMM 路径，将缓存预算压低到一个连续区段即可用的下限。串行和四线程均通过上述 15 次对照。逐元素比较采用绝对容差 $5\times10^{-13}$ 和相对容差 $10^{-13}$。

## 独立内核计时

[基准程序](benchmark.py)按原图重新生成分开计算的 `e` 和 `f` 标量循环。输入为满足所需置换对称性的合成张量。计时只包括双投影的两组循环及其暂存分配，省略参考态、Gram 构造、Fock、能量求和与文件读写。分子能量和完整耗时另见[NEVPT2 标准结果](../../../docs/gpu/BENCHMARK.md#sc-nevpt2-基态)。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
taskset -c 0,2,4,6 python3 -B tools/sequant_pass/nevpt2/benchmark.py --repeat 5
taskset -c 0,2,4,6 python3 -B tools/sequant_pass/nevpt2/benchmark.py --repeat 5 --l2-bytes 2097152 --latency-macs 476
```

2026-12-21 在 i7-13700K、GCC 11.4、`-O2`、OpenBLAS 上实测。每次在同一进程内先预热并检查两个完整输出，再交替计时五轮。表内为中位数，单位为毫秒。两次运行的原标量循环计时也有明显变化，因此只比较同一轮内的两个实现。两种配置共 16 个张量的最大 Frobenius 误差为 $4.072\times10^{-13}$，`failed` 和 `abs_fallback` 均为 0。

| 活性轨道数 | 第一轮标量 | 默认参数 | 倍数 | 第二轮标量 | 指定探测参数 | 倍数 |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 7.55 | 2.90 | 2.60 | 2.59 | 1.21 | 2.14 |
| 8 | 38.02 | 8.30 | 4.58 | 22.55 | 5.26 | 4.29 |
| 10 | 220.70 | 43.60 | 5.06 | 132.09 | 22.11 | 5.97 |
| 12 | 1340.04 | 166.78 | 8.03 | 899.47 | 88.67 | 10.14 |
