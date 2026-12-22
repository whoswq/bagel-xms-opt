# 甲醛双态 CASCI(10,10) 的 XMS 对照

本例使用[本轮重新优化的 SA2-CASSCF(8,8) 参考](../README.md)固定轨道。载入甲醛归档，将闭壳层数从 4 改为 3，活性轨道数从 8 改为 10，设置 `algorithm=noopt` 后重新求解两个单重态。扩展后没有再优化轨道，应与四组全程 SA2-CASSCF 测试分开比较。

## 参考和精度

甲醛使用 cc-pVDZ 轨道基组、cc-pVDZ-JKFIT 拟合基组，有 38 个 MO、63 504 个 $M_S=0$ 行列式和 19 404 个单重态 CSF。XMS-CASPT2 使用 SS-SR 内收缩、0.2 $E_h$ 虚移、全电子相关及 SMITH V2。[完整记录](results/ci10.json)包含几何、输入、编译配置、收敛和各次计时。能量单位为 $E_h$，含核排斥能。

| 方法 | $E_0$ | $E_1$ | 能隙 |
| --- | ---: | ---: | ---: |
| CASCI(10,10) | −114.000392940363 | −113.830903833054 | 0.169489107309 |
| XMS-CASPT2 | −114.202843873142 | −114.056770833397 | 0.146073039745 |

CASCI 两根末次残差分别为 $4.75\times10^{-12}$ 和 $4.47\times10^{-12}$。用 PySCF 单重态 FCI 从归档导出的 MO 积分重建两列 CI 系数，态能和能隙相对 BAGEL 的最大差分别为 $3.70\times10^{-13}$ 和 $3.13\times10^{-13}\,E_h$。两列系数与两根能量按态序配对，跨程序比较有符号的非对角矩阵元还需统一根相位。

三次独立 XMS 行列式计算均为 12/12 步，最大残差 $8.70\times10^{-11}$ 以下。态能和能隙在日志精度内一致。便携包中两种自旋表示的全部八次 CPU 回放相对独立 XMS 参考的态能或能隙最大差小于 $2.28\times10^{-13}\,E_h$。

## 单线程计时

本机 i7-13700K，逻辑核 8。三个独立 CPU 进程均从同一归档读入参考，计时从创建 SMITH 对象到求解结束，排除读取归档。行列式 XMS 中位数 **8.060 s**，其中 RDM 和分母为 7.63 s，约占 95%。另测导出完整 MO 积分的变换，三次中位数 20.615 ms。该变换只用于准备其他求解器的输入，不重复计入 SMITH。

[便携包的本机 CPU 回放](results/replay_1t.tsv)采用 AVX2，保留同一进程，在每轮计时前重新读入归档。时间单位为秒。两种表示均未调用 CUDA。

| 表示 | 首轮 | 后三轮中位数 |
| --- | ---: | ---: |
| 行列式 | 8.457 | 8.304 |
| 单重态 CSF | 2.699 | 2.645 |

## 复现与单卡输入

先按[构建与测试流程](../README.md)得到 `$work` 下的主程序、参考和 `$work/bundle/package`。配置相同的 Intel MPI、MKL、Boost 和 Python 环境。下面的第一步使用已有 CAS(8,8) 归档，重新计算 CASCI(10,10)，生成 `input.npz` 并运行首次 XMS。第二步核验输入，生成单重态表与回放包，补齐后两次 XMS 计时。

```sh
export BAGEL_SHARE="$repo/src/basis" I_MPI_FABRICS=shm I_MPI_PIN=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BAGEL_NUM_THREADS=1
taskset -c 8 "$PYTHON" -B "$xms/h2co10.py" --bagel "$work/BAGEL" \
  --probe "$work/xms_probe" --parent "$work/cases/h2co8" --out "$work/casci10"
taskset -c 8 "$PYTHON" -B "$xms/current/large/make_case.py" --build "$work" \
  --source "$work/casci10" --package "$work/bundle/package" --out "$work/extra" --repeat 3
```

只需把 `$work/extra/ci10.tar.gz` 解压到已有便携包目录。`run10.sh` 沿用原回放程序，只选 `ci10`。包内有 `input.npz`、BAGEL 归档、期望能量、CSF 表和五组配置，不含新库。下列命令分别用于安装有对应 CUDA 动态库的 CPU 主机和只暴露一张卡的测试机。输出目录应为新目录。

```sh
tar -xzf ci10.tar.gz
MODES='cpu-csf cpu' taskset -c 8 bash run10.sh ci10-cpu 3 1
CUDA_VISIBLE_DEVICES=0 MODES='gpu-csf gpu-det' bash run10.sh ci10-device 3 4
```

读取 `ci10/input.npz` 时先取出 `cas_energies` 用于校验，再将其余数据交给微扰求解器，行列式维度上限至少为 63 504。`ci` 为两列、α 行列式在外、β 行列式在内的数组。此处只记录本机 CPU 的核验和计时。
