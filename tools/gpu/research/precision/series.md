# 五组 DF-RHF 白化与收敛对照

2026-12-21 · [论文](../../../../papers/df-rhf-precision/main.tex) · [离线复核](../../../../papers/df-rhf-precision/reproduce/README.md) · [首次实验](README.md)

固定输入的检验取两套噁唑基组的全部无序 AO 对，再取两套萘基组和 TPE 各 96 列。每套只用一个几何。原生路径和谱白化均独立从原子初猜开始。全部对照按论文第 4 节及附录 C 判定。

## 复算入口

从项目根目录运行。使用已构建的 CPU、CUDA 目录，环境与[开发说明](../../../../docs/gpu/DEVELOPMENT.md)一致。CUDA 构建需支持 cuSOLVER 和 GEMMul8。先按所在环境的约定选取并锁定一张空闲设备，令 CUDA_VISIBLE_DEVICES 仅暴露该设备。将 CPU_BUILD、CUDA_BUILD 设为相应构建目录，WORK 设为尚不存在的工作目录。示例绑核与本次主机一致。

~~~sh
export CORES4=8-11 CORES8=0-7
bash tools/gpu/research/precision/run_series.sh "$CPU_BUILD" "$CUDA_BUILD" "$WORK"
~~~

[串行脚本](run_series.sh)提供相同的输入、程序、路径开关和记录格式，便于单卡复测。本次分批构建和运行，GPU 进程按单卡锁串行执行，CPU 作业与部分 GPU 作业重叠。串行脚本不复现排队、并发或计时。设备为 24 GiB RTX 3090，主机为 Xeon Silver 4310，单 MPI 进程，OpenMP 和 MKL 同线程数，CUDA 12.9、GEMMul8 3.5.7。全部 GPU RHF 使用四个主机线程。CPU 端噁唑和萘用四线程，TPE 用八线程，萘的大基组另做八线程复测。新数据不用于报告加速比。

[输入和日志提取](series.py)按原子顺序、坐标单位、基组、求解方式、收敛与校正字段、能量和步数核对日志。以下命令分别重建输入、从已有结果提取标量。它们不启动电子结构计算。

~~~sh
python3 -B tools/gpu/research/precision/series.py inputs "$WORK/regenerated"
python3 -B tools/gpu/research/precision/series.py collect "$WORK" "$WORK/recheck.json"
~~~

原始日志保存在本轮独立工作目录。离线包用 `series.json` 和 `products/*.csv.gz` 保存核对所需的标量，省略主机路径和程序横幅。复测时把两者放到一份新解压的复核包的 `inputs/` 下，再按复核说明运行脚本。部分检查针对论文中的数值结论，异机复测若不一致应保留差异。

## 固定输入

* [full_product.cc](full_product.cc) 复用 [GPU 白化程序](../check_whitening.cu)，CPU 生成同一组二进制双精度输入。原生 MKL 和 cuBLAS 各执行一次 DGEMM。Ozaki II 与补偿乘法分两个面板处理。二进制四倍精度按辅助指标顺序累加得到 $H$，再舍入到双精度得到 $R$。先在四倍精度中作差，再以 long double 累计平方和。另直接测量 18 模输出与两种原生结果的距离。
* [逐组结果](../../../../papers/df-rhf-precision/reproduce/results/products.csv)按 1e−12 绝对或相对范数判定。五组主测共 14,096 列，含三列零。16、18 和 20 模逐列对 $H$ 均通过。18 模在全部 14,093 个非零列都优于两种原生 FP64，12 模的整块误差在五组中都大于两种原生结果。
* 噁唑 aug-cc-pVDZ 的 10,153 列中，以原生 GPU 为参照会拒绝 33 列，均为对角列。全量内取原规则的 96 列得到 9 列。独立准备同样 96 列，四线程为 9 列，一线程为 6 列。这些重复与子集不再计入总数。萘的两组输入同时改变基组和辅助截断，不能从它们推断单个参数的效应。

## 收敛和校正

* [CPU 谱白化](../metric_reference.py)使用独立的度量求解。[校正程序](refined_cpu.py)从同一源码生成，仅在谱因子进入 RHF 前插入保留空间校正。校正和复核使用四段拆分、十项 MKL 乘法和 binary128 累加。复核反转乘法结合顺序，使用完整矩阵。它与校正共享乘法例程。
* [GPU 校正对照](refine_control.py)把零次、一次和自动停止放到同一诊断程序，固定输入和主机线程。强制提前停止是负对照。TPE 在一次更新后残差仍为 2.35e−11，自动模式两次后为 2.46e−13。五组自动模式均复现各自的常规 GPU 谱白化能量。
* 交换开关检查同一密度的两次 Fock 构建，只有最终通过 14 模复核的值才作为能量终值。另行从头使用 14 模交换和将投影提高到 20 模，分别与默认谱白化路径比较。原生 GPU 与谱白化 GPU 各自三次独立启动。收敛能量只反映实现一致性。
* [计算记录](../../../../papers/df-rhf-precision/reproduce/inputs/series.json)、[终值与迭代诊断](../../../../papers/df-rhf-precision/reproduce/results/pairs.csv)和[同密度检查](../../../../papers/df-rhf-precision/reproduce/results/series.csv)分开保存。终值按论文 1e−10 Eh 判定，两端残差均须小于 1e−10。共同未收敛步按八位小数打印值比较，可能受打印精度影响的判定另列。
