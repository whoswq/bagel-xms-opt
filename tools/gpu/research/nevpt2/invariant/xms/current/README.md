# 同轨道 XMS-CASPT2 实测

**本次重编了本地源码，重新优化了四组 SA2-CASSCF 参考，并对每组做了三次独立的整程和微扰计时。** 所有 XMS 路径都使用等权两单重态、SS-SR 内收缩、0.2 $E_h$ 虚移、全电子相关和 SMITH V2。总能量包含核排斥能。

## 独立进程的能量与耗时

[实测记录](results/energies.json)保存了几何、逐次计时、双根迭代步数、末步残差和参考态重建误差。每列时间取三次中位数，单位为毫秒。

| 体系 | 活性空间 | $E_0$ / $E_h$ | $E_1$ / $E_h$ | 能隙 / $E_h$ | 整程 | XMS 微扰 | 导出用 MO 变换 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiH | (2,2) | −8.008163369507 | −7.884252673514 | 0.123910696 | 337.78 | 2.916 | 1.149 |
| H₂O | (4,4) | −76.235398801573 | −75.933291782405 | 0.302107019 | 507.22 | 12.366 | 2.873 |
| H₂CO | (6,6) | −114.198287792019 | −114.048735721493 | 0.149552071 | 590.00 | 84.184 | 20.508 |
| H₂CO | (8,8) | −114.201668354951 | −114.054603770894 | 0.147064584 | 1845.82 | 481.222 | 20.760 |

- **整程**计时从启动 BAGEL 到进程退出，依次执行分子积分、RHF、SA-CASSCF 和 SMITH，中间不保存归档。小体系的进程启动和库初始化占比较大。
- **XMS 微扰**从独立归档读入参考态后计时，含 SMITH 构造和求解。每次使用新进程。表内能量取这个路径的首个样本。所有整程和归档样本间的最大态能或能隙差为 $4.03\times10^{-11}\,E_h$ 以下。
- **导出用 MO 变换**单独测量 [xms_probe.cc](../xms_probe.cc) 从 BAGEL 的 DF 积分和轨道重建完整 $h$ 和 $(pq|rs)$ 的时间，不含文件写入。若其他求解器直接读取稠密 MO 积分，可把这项列为额外准备成本。XMS 本身已有积分变换，不能再加一次。

轨道基组均为 cc-pVDZ。LiH 键长 1.60 Å，拟合基组 SVP-JKFIT。水和甲醛使用 cc-pVDZ-JKFIT。水从序号 3、5、6、7 的轨道起算，序号从 1 开始。具体输入与选轨逻辑见 [benchmark.py](../benchmark.py)。四组轨道基组的闭壳层、活性、虚轨道数分别为 1/2/16、3/4/17、5/6/27、4/8/26。

[experiment.py](experiment.py) 要求 RHF 残差小于 $10^{-11}$，SA-CASSCF 收敛阈值 $10^{-10}$，最终 CI 残差不超过 $10^{-11}$。四组 XMS 两根迭代步数依次为 5/6、12/14、13/13 和 14/14，最大末步残差 $9.49\times10^{-11}$，低于 $10^{-10}$。每份 `input.npz` 都由同次新生成的 `ref.archive` 导出，经实积分对称性检查，使用 PySCF 单重态 FCI 重建两列 CI 系数。重建态能与归档最大差 $6.88\times10^{-12}\,E_h$，能隙最大差 $9.95\times10^{-14}\,E_h$。比较不同程序的有符号非对角量前仍需统一根相位。

## LiH 梯度与非绝热耦合

[derivatives.py](derivatives.py) 一次计算两根能量梯度和两个方向的完整导数耦合。`nacmtype=full`，`ciderivative=true`，约定为 $d_{01}=\langle\Psi_0|\partial_R\Psi_1\rangle$。H 位于 Li 的正 $z$ 方向。四个目标的 Z 方程分别迭代 10、7、10、9 步，最大轨道和缩放 CI 残差为 $5.67\times10^{-11}$ 和 $1.74\times10^{-11}$。三次独立进程的整程中位数为 364.50 毫秒。

| 量 | 解析 | 差分步长 0.001 bohr | 差分步长 0.0005 bohr |
| --- | ---: | ---: | ---: |
| $\partial_{H_z} E_0$ / ($E_h$/bohr) | −0.0018298753 | −0.0018298981 | −0.0018298841 |
| $\partial_{H_z} E_1$ / ($E_h$/bohr) | −0.0278114157 | −0.0278114294 | −0.0278114186 |
| $d_{01,Li_z}$ / bohr⁻¹ | −0.1282134260 | −0.1282132732 | −0.1282132732 |
| $d_{01,H_z}$ / bohr⁻¹ | 0.0130618348 | 0.0130616821 | 0.0130616823 |

两根的梯度由独立整套 SA2 参考和 XMS 能量做中心差分。小步长下最大差为 $8.85\times10^{-9}\,E_h$/bohr。导数耦合由 BAGEL 的 [FiniteNacm](../../../../../../../src/smith/caspt2energy.cc) 另做六个笛卡尔分量的数值核验，包含 CI、轨道、基函数和跃迁密度项。两步长相对解析值的最大差均约 $1.53\times10^{-7}$ bohr⁻¹，减半步长未消除该差异。解析 $d_{01}+d_{10}$ 各分量绝对值不超过 $10^{-10}$ bohr⁻¹。输出精度为小数点后十位，详见[逐项记录](results/derivatives.json)。这些结果没有检验简并极限。

位移目录 `plus1000`、`minus1000`、`plus500`、`minus500` 的数字以 $10^{-6}$ bohr 为单位。只移动 H 的 $z$ 坐标，使用 BAGEL 的 1 bohr = 0.52917721067 Å。每个目录同时保存 `input.npz` 和 [overlap.cc](overlap.cc) 生成的 `mo_overlap.npy`。矩阵行为中心的 MO，列为位移的 MO。交换几何独立计算，转置差的 Frobenius 范数至多 $4.18\times10^{-15}$。

## 复现 CPU 构建

本机仓库版本为 `f9c3fd4`，最后修改 `src/` 的提交为 `97f0dc4`，构建时 `src/` 无未提交改动。BAGEL 1.2.0 通过 `--enable-smith` 配置。[compile.sh](compile.sh) 从当前 Makefile 清单编译 755 个库源文件、主程序与两个探针。MPI 包装器实际调用 GCC 11.4.0，使用 `-O2 -g0 -DNDEBUG -fopenmp -fPIC`、Intel MPI 2021.19、MKL LP64、Boost Serialization 1.82。配置器传入的 `g++-12` 会被 MPI 包装器替换。脚本核对源码、头文件、对象、链接产物的修改顺序和加载的库。正式 CPU 计时绑定 i7-13700K 的逻辑核 8，单进程单线程。Python 3.11.7、NumPy 1.26.4、PySCF 2.15.1。

从仓库根目录运行。先加载 Intel MPI 和 MKL 的工具链，`BOOST_ROOT` 指向 Boost 前缀，`PYTHON` 指向上述 Python。`LD_LIBRARY_PATH` 需包含对应的运行库目录。按机器实际可用的 CPU 核号调整 `taskset`。

```sh
repo=$PWD
xms=$repo/tools/gpu/research/nevpt2/invariant/xms
work=$(mktemp -d)
cd "$work"
"$repo/configure" --enable-smith --with-mpi=intel --enable-mkl \
  --disable-scalapack --enable-openmp --with-boost="$BOOST_ROOT" \
  --prefix="$work/install" CC=gcc-12 CXX=g++-12 CXXFLAGS="-O2 -g0 -DNDEBUG"
bash "$xms/current/compile.sh" 8 "$xms/xms_probe.cc"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$BOOST_ROOT/lib"
taskset -c 8 "$PYTHON" -B "$xms/current/experiment.py" --build "$work" \
  --out "$work/cases" --repeat 3
taskset -c 8 "$PYTHON" -B "$xms/current/derivatives.py" --build "$work" \
  --lih "$work/cases/lih/summary.json" --out "$work/diff" --repeat 3
```

## 同一归档的 CPU 与单卡回放

[gpu_probe.cc](gpu_probe.cc) 只对给定的 SA2 归档求 XMS 能量。每次从磁盘重新读取参考，计时从创建 SMITH 对象开始，至求解完成并在 GPU 模式下同步设备结束。同进程的第一次单列，后续若干次取中位数。GPU 请求采用 FP64，开启 DF、残差和子空间计算，CSF 模式另请求 GPU 高阶密度矩阵。小矩阵可回退 CPU。`audit-csf` 只运行一次以核查设备结果。[run.sh](run.sh) 会检查两个态的收敛、能量与能隙，并要求 GPU 路径有设备执行记录。`gpu_steps`、`iters` 和 `cuda_stages` 按全部测量累计。实际选路以各次日志中的 `CASPT2_GPU_*` 为准。

本机隔离了编译环境，使用 CUDA 12.4 的动态库，只运行便携包内的 CPU 路径。表中时间为毫秒，取首次后的三次中位数。两种输入都从同一归档出发。CSF 表由仓库的[生成程序](../../../../../../csf_table/generate_bgcsf.py)产生。64 个样本与独立 CPU 参考比较的最大能量或能隙差小于 $3.0\times10^{-13}\,E_h$。没有在本机执行 CUDA 内核。

| 体系与活性空间 | [1 线程行列式](results/replay_1t.tsv) | 1 线程 CSF | [4 线程行列式](results/replay_4t.tsv) | 4 线程 CSF |
| --- | ---: | ---: | ---: | ---: |
| LiH (2,2) | 2.256 | 2.173 | 3.310 | 2.338 |
| H₂O (4,4) | 10.401 | 10.411 | 8.167 | 6.779 |
| H₂CO (6,6) | 75.910 | 73.902 | 43.779 | 41.353 |
| H₂CO (8,8) | 466.979 | 343.657 | 241.167 | 193.548 |

[package_gpu.py](package_gpu.py) 面向 x86-64、AVX2、glibc 2.35 和 SM90。它复用本次新编 CPU 对象，给 SMITH 和 FCI 的 7 个相关源文件启用 `BAGEL_CUDA`，加入 9 个 CUDA 编译单元。回放范围限于固定参考的 XMS 能量，不含 GPU 上的 RHF、CASSCF 或导数整程。构建使用 NVCC 12.9.86，链接与目标容器匹配的 CUDA Runtime 12.4.127、cuBLAS 12.4.5.8 和 cuSOLVER 11.6.1.9。编译沿用项目的 CUDA C++14 设置，GCC 11.4 将 CI 头文件内三处 `if constexpr` 作为 C++17 扩展接受并发出警告。

包内提供 MKL、Intel MPI、Boost 及对应的 C++ 运行库。目标环境提供 CUDA 12.4。`CUDA_HOME` 指向带 `bin/nvcc` 的工具链，`CUDA_RUNTIME` 是包含 `cuda_runtime`、`cublas`、`cusolver`、`cusparse` 和 `nvjitlink` 子目录的 Python NVIDIA 软件包目录。`CUBLAS_INCLUDE` 是编译所用的 cuBLAS 头文件目录。

```sh
"$PYTHON" -B "$xms/current/package_gpu.py" --build "$work" --cases "$work/cases" \
  --cuda "$CUDA_HOME" --runtime "$CUDA_RUNTIME" --cublas-include "$CUBLAS_INCLUDE" \
  --out "$work/bundle"
```

在目标环境的新目录解包后，以下命令使用一张可见 GPU、四个主机线程。每个计时项首轮单列，另取五次连续求解的中位数。程序写出 `results/results.tsv` 和完整日志。若某一组失败，程序继续其余组并以非零状态退出。

```sh
tar -xzf xms-sm90.tar.gz
CUDA_VISIBLE_DEVICES=0 bash package/run.sh results 5 4
```
