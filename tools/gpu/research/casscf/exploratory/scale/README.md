# 萘和二苯乙烯的容量分析

萘的 18 原子构型来自 [Psi4 BAKERJCC93](https://github.com/psi4/psi4/blob/e22f6fbec61193605016155fff6ac3ec3f4fd99e/psi4/share/psi4/databases/BAKERJCC93.py#L760-L781)，单位为 bohr。内存估算使用 13 个根的 CAS(10,10)。独立的[跃迁分析](../literature.md#萘-sa3-的收敛轨道和跃迁密度)使用[三态输入](inputs/naphthalene.json)。[二苯乙烯](inputs/stilbene14.json)的容量测试使用 SA3-CAS(14,14)。两者的容量估算都不计入[单卡性能基准](../../stable/README.md)。

## 二苯乙烯的容量测试

[日志摘要](results/stilbene_capacity.json)记录 CSF 表与程序哈希、CPU 核号和内存峰值。RHF 和 DF 在 GPU 上运行，CI 回退到主机，日志出现 `using host CI`。

- 主机进程观测到的峰值 RSS 为 30.37 GiB，显存最高采样值为 2,927 MiB（2.86 GiB）。GPU 采样间隔 0.5 秒。这些数字只适用于启动到首个宏步期间的混合执行。
- 首次三态 CI 共 21 次迭代，最大残差 8.36e-9。首个宏步 174.13 秒，其中 FCI 和 RDM 173.98 秒（99.92%）。首个轨道梯度为 1.08e-3。这个时间不能代表后续宏步。
- 检测到 CI 回退后，诊断程序在首个宏步结束时主动停止，故退出码为 −15。没有完整 CASSCF 收敛或最终三态能量，也没有用于性能排名的时间。

## 显存与主存

[结构计数程序](csf_counts.py)逐轨道计数单重态自旋耦合路径。[计算结果](memory.json)含与已生成的 CAS(6,6)、(8,8)、(10,10)、(14,14) 表核对的记录。容量单位 GiB 为 2³⁰ 字节。下表为源码对应的数组或预检值，不对不同时期的工作区求和推断实测峰值。

| 容量 / GiB | 萘 | 二苯乙烯 |
|---|---:|---:|
| 一份三角 AO 三中心张量，8 Q N(N+1)/2 字节 | 2.18 | 0.31 |
| 原始与白化两份 | 4.36 | 0.62 |
| BGCSF01 文件 | 0.035 | 12.80 |
| GPU CI 预检中的非稀疏表项 | 2.12 | 113.20 |
| GPU CI 预检合计 | 2.19 | 141.64 |
| GPU σ 的 B 和 W 加 RDM 有序工作区 | 0.40 | 25.11 |
| CPU 的 U、Uᵀ 和 E | 0.038 | 13.97 |
| CPU 的对称激发表 | 0.023 | 8.75 |

集群主机有 125 GiB 内存，试跑前可用约 120 GiB。每次限定 GPU 0，一张 24 GiB RTX 3090，显存预算 95%。[GPU CI 预检](../../../../../../src/multi/casscf/cuda/ci/ci.cu#L596)发生在已建立主机表之后。二苯乙烯仅主机常驻稀疏表就约 22.72 GiB。构造对称表的临时空间约 4.32 GiB，另有 2.16 GiB 对角计划、按单态复用约 4.03 GiB 的 RDM 工作区，以及 Davidson 向量、积分和线程工作区。

### CAS(14,14) 制表实测

集群用项目原有 [BGCSF01 生成器](../../../../../csf_table/generate_bgcsf.py) 单进程制表，墙钟 607.18 秒，峰值 RSS 25,244,376 KiB（24.075 GiB）。表文件 13,745,036,064 字节，SHA-256 为 `1b79c5ddcf21f9a9a22368b62ee62d728965b3e80156866131330fafd6666cf9`。文件头、两个 CSR 的末尾偏移和文件大小与结构计数吻合。变换矩阵和有序激发表实际非零元分别为 96,941,130 和 685,917,766。生成用时单列，后续作业由磁盘读取表。

## GUGA 的作用

- 萘能在现有实现中使用设备 CI。SA13 走通用的隐式 σ 路径。换用 GUGA 无法直接解决这个输入的轨道优化问题。
- 二苯乙烯已有自旋适配的 CSF 基底。沿 [GUGA 的图路径](https://pubmed.ncbi.nlm.nih.gov/31492066/)按需生成耦合系数，可以减少静态激发表的存储。该文介绍自旋适配的图算法，不能用来推断这里的 GPU 加速比。
- 即使去掉全部静态表，[σ 内核](../../../../../../src/multi/casscf/cuda/ci/sigma.cuh#L247) 的 B、W 仍需 13.02 GiB，[RDM](../../../../../../src/multi/casscf/cuda/ci/ci.cu#L464) 有序工作区还需 12.09 GiB。两者共 25.11 GiB，已超过显卡总容量。要让 CAS(14,14) 在这张卡上做设备 CI，还要按态或按轨道对分块，缩短中间量的生存期。按单态计，两项分别约 4.34 和 4.03 GiB。GUGA 是候选方案之一，单独引入它仍不能解除这一内存限制。

## 复核

从仓库根目录执行以下命令。`exe` 指向已构建的 [probe 驱动](../../../build.sh)，`work` 是独立工作目录，`lock` 是单卡作业共享的锁文件。结构计数和测试无需 GPU。完整 CSF 表在源码树之外生成。[容量诊断](capacity.py)发现 CI 回退主机时会在首个完整宏步后停止并返回非零状态。

```bash
scale=tools/gpu/research/casscf/exploratory/scale
python3 -B "$scale/test_scale.py"
python3 -B "$scale/csf_counts.py"
mkdir -p "$work/cas14"
(ulimit -v 67108864
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 4-7 python3 -B tools/csf_table/generate_bgcsf.py --norb 14 --nelec 14 --out "$work/cas14/cas14-14.bgcsf")
taskset -c 4-11 python3 -B "$scale/capacity.py" "$exe" "$work/cas14/cas14-14.bgcsf" "$work/mixed14" --lock "$lock"
```
