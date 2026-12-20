# GPU4PySCF 单体 TPE 对照

用仓库的 `tpe1-pipeline.json` 几何、`src/basis/aug-cc-pvdz.json` 和 `src/basis/aug-cc-pvdz-jkfit.json`，直接转换 C 和 H 每个壳层的角动量、指数和收缩系数。球谐函数、闭壳层中性分子、DF-RHF、176 电子、88 个占据轨道、DIIS 历史 5、最多 100 轮，不用点群。按 BAGEL 的 0.52917721067 Å/Bohr 换算，核斥能为 2147.321463697464 Eh。记录两个基组文件的 SHA-256，详情见 [逐次数据](results.json)。

## 环境和安装

集群的独立工作目录为 `/home/cbwang/bagel-opt-gpu/gpu4study`，仓库位于相邻的 `next`。用系统 Python 3.12.3、CUDA 驱动 535.309.01、系统 CUDA 12.0 动态库和项目的 CUDA 12.9 运行时及 cuBLAS，单 RTX 3090。通过远端清华镜像下载的七个大体积 wheel 的 SHA-256 均与本机独立下载的 PyPI 包匹配。以下命令在独立工作目录执行，使用默认 PyPI 也可。系统未安装 ensurepip，因此使用系统 pip 的 `--python` 在独立环境内安装。

```bash
st=../next/tools/gpu/research
python3 -m venv --without-pip py
python3 -m pip --python py/bin/python install -r "$st/gpu4pyscf/requirements.txt"
python3 -m pip --python py/bin/python check
unset CUDA_PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export LD_LIBRARY_PATH="$PWD/../deps/cu129/lib:$PWD/py/lib/python3.12/site-packages/cutensor/lib"
python3 ../next/tools/gpu/inputs.py inputs
src=inputs/tpe1-pipeline.json
for pct in 80 26; do
    if test "$pct" = 80; then budget=20114099400; else budget=6537082304; fi
    python3 "$st/time_gpu.py" "test$pct.log" py/bin/python "$st/gpu4pyscf/run.py" \
        "$src" --budget "$budget" >>test.jsonl
done
python3 "$st/gpu4pyscf/collect.py" test.jsonl test80.log test26.log >test-results.json
```

## 如何对齐

脚本仅在单次测试的 Python 进程内调整三个行为，不改写已安装的库文件。

* 在 GPU4PySCF 1.9.4 中，AO 重叠默认阈值 1e-6 会丢弃 3 个轨道方向。调整到 1e-8 后保留全部 778 个。辅助度量默认先作 Cholesky，脚本让库选择自带的特征分解分支，阈值 1e-8，2876 维中保留 2874 维。
* 每轮使用库的真实密度和未外推的 Fock 计算 ‖FDS−SDF‖F / 778。将原生梯度门限置为 0，避免它按能量和梯度提前退出。在回调中第一次低于 1e-12 时结束并读取该轮能量。初猜沿用 GPU4PySCF 的 MINAO，DIIS 采用库的 CDIIS。两边的迭代轨迹和轮数可能不同。`--native` 只供诊断，会恢复这两种默认截断和原生停止条件，未用于正式数据。
* 给 CuPy 池设置与 BAGEL 同一数字的字节上限。库的 DF 规划读取 CUDA 驱动全局余量，不识别池上限。测试时对 df 和 df_jk 的可用量查询取原值和池余量中的较小值。池余量由上限减去在用字节数算出，若请求排除池缓存则减去整个池的已分配字节数。两种程序统计的缓冲区范围不同，预算不包含 CUDA 上下文和池外分配。表中的峰值由 nvidia-smi 每 100 ms 采样整卡，可能漏过短暂峰值。

## 计时口径

每次启动新进程，使用已有的磁盘缓存。预热时发现 AO 数量不匹配，终止了该次试算，未使用其结果。没有清空驱动和 CuPy 的编译缓存，不能把测得的进程耗时当成首次安装后的完全冷启动。每次 `kernel_s` 均从调用 `mf.kernel()` 前同步 CUDA 开始，到终止回调退出后同步 CUDA 结束，含初猜、DF 构造、全部 SCF 轮次和残差检查。`molecule_and_kernel_s` 另含分子和方法构造。墙钟自父进程启动 Python 计至进程退出，含导入、CUDA 上下文、输出和清理。首个高预算进程启动时，先前预热进程正在退出，采样起点仍见其显存，复测应使用空闲 GPU。

## 逐次检查

* `high1.log` 采用 20114099400 字节预算。59 轮，残差 9.096e-13，能量 −996.3003363786215 Eh，墙钟 94.669 秒，kernel 93.456 秒。6,538,717,872 字节的白化三中心积分全部驻留设备。
* `low1.log` 采用 6537082304 字节预算。59 轮，残差 9.066e-13，能量 −996.3003363786197 Eh，墙钟 100.905 秒，kernel 98.693 秒。相同的白化张量全部驻留主机，采样峰值 3529 MiB。另加 `--save-occ low1_occ.npy` 将 778 × 88 的占据轨道按 PySCF AO 顺序保留，保存耗时约 0.001 秒，已计入墙钟，未计入 kernel。
* `high2.log` 在基线显存 10 MiB 的空闲卡上复测，峰值 10501 MiB。59 轮，残差 9.094e-13，能量 −996.3003363786233 Eh，墙钟 95.249 秒，kernel 93.800 秒。第 2 轮到第 59 轮回调之间的时间差除以 57 得到平均 1.3531 秒/轮，其中包含对角化、DIIS、J/K 和残差回调。此次附加 `--save-occ high2_occ.npy --save-metric .`，从已运行的特征分解保留完整的 j2c、w、v 数组。设备到主机拷贝 0.029 秒计入 kernel，轨道与度量保存共 0.034 秒仅计入墙钟。后两次输出中的 `energy_terms` 均直接读取库的 scf_summary，未重复计算。

三次结果与 [PackedWhitenedDF CPU 参照](../README.md) −996.30033646283118 Eh 相差约 8.42e-8 Eh。相对 1e-12、绝对 1e-12 判据下 abs_fallback=0、failed=3。若以相对 1e-10、绝对 1e-12 判据衡量，abs_fallback=0、failed=0。与 BAGEL GPU 直接对照时相差约 1.10e-7 Eh，两档相对容差均超出。此处报告匹配输入和残差后的性能，能量差需单独排查。高预算只有两次、低预算只有一次，未估计运行时间置信区间。
