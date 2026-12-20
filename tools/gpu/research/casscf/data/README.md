# TPE 的 CASSCF 数值记录与复核

[主报告](../research.md)使用同一份合成 TPE 单体（`ta`），中性，176 个电子，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，778 个球谐 AO、2,876 个辅助函数。原始 README 基准的几何构型尚未核实。这里只汇总能量优化和电子波函数诊断。早期[五套体系的性能测量](../energy_suite.md)和[独立 RHF 数值实验](../../rhf_precision.md)各自保存。

本表收录三组研究指定的 **24 份不同作业日志**。23 次收敛，1 次达到 300 个宏步的上限。文件摘要相同的 `resume20` 与 `SA2-8` 是同一次计算，只计一次。固定轨道 CI、曲率位移、构建测试和参数试跑不计入优化次数。

| 来源 | 作业 | 控制条件 |
|---|---|---|
| [ABCD](../abcd/results.json) | `cpu-A` 至 `cpu-D`、`gpu-A` 至 `gpu-D`，共 8 次 | 按后端独立生成两份 RHF 初态。CASSCF 使用相同原始 DF 积分，交叉改变初态与白化方法，优化器用 FP64 |
| [固定 GPU D 初态](../spectral/results.json) | `D18`、`D20`、`D20R`，共 3 次 | 92 个宏步、1,357 个微步。分别调整试算精度、谱投影模数和恢复条件 |
| [态平均与空间](../sa3/results.json) | `SA2-8`、`SA3-8`、`SA2-10`、`SA3-10`、`alt-10` 和 8 次读入轨道的计算 | 改变平均态数、起始轨道或活性空间。`continued` 从未收敛的 `alt-10` 最后一步重启，单独计时 |

CPU 为 Intel Xeon Silver 4310。CPU 作业使用 8 个物理核，GPU 作业使用 4 个主机物理核和编号为 0 的一张 NVIDIA GeForce RTX 3090 24 GiB。各作业只测一次。文件内硬件名称和线程数描述这些存档的运行条件。生产调度根据实际设备资源和计算规模选择路径。

## 表格字段

### [逐次作业](runs.csv)

- `run` 是本组数据的唯一编号。`start` 区分原子初猜、已存 RHF、已优化轨道与重启。`two-C/D` 和 `rhf-C/D` 分别以 CPU C、D 的 RHF 轨道做 SA2、SA3。`from-C/D` 从 SA2 终态重启 SA3。`cpu-high-3` 是 CPU D 初态的三态对照。
- `nstate` 为等权平均的单重态数。`active_electrons` 和 `active_orbitals` 给出活性空间，`csf` 为自旋适配组态数。CAS(8,8) 有 1,764 个 CSF，CAS(10,10) 有 19,404 个。以原始 RHF 轨道从 1 编号，八轨道为 80、86、87、88、104、109、111、112，十轨道主方案增加 83、113，备选用 81 代替 83。读入重排轨道时按[初态记录](../sa3/seeds/README.md)辨认物理轨道。
- `cas_df` 描述进入 CASSCF 时的白化。`spectral20/18` 表示 20 模校正和 18 模投影，`spectral20/20` 使用 20 模投影。`spectral_split` 和 `cpu-spectral-split` 表示补偿 CPU 谱白化，后者包括将已有 CPU 积分载入 GPU 的对照。`optimizer_precision` 单列后续优化器的策略。自适应路径可按形状与收敛情况选择 FP64、Ozaki II 或受保护的 FP32 试算。`cumulative_recovery` 为 1 时允许累计下降解除停滞保护。实际使用次数见[分项统计](../sa3/benchmark.csv)和[固定初态对照](../fast/README.md)。
- `wall_s` 为进程墙钟秒数，含初始化和该程序写出的诊断数据。`includes_RHF=1` 才包含本次独立 RHF。`RHF_Eh` 也可以是已载入的起始能量。`RHF_s`、`CASSCF_s` 是日志的模块时间。`optimizer_s` 取内部计时，`micro_s`、`denom_s` 是其中的微迭代与分母部分，不能重复相加。空值代表未记录或不适用。
- `macro` 和 `micro` 是执行次数。`orbital_rms` 是收敛轨道梯度 RMS。`E0_Eh` 等取半正则化前的收敛态能量，`gapji_Eh` 为 $E_j-E_i$。SA2 的第三根由事后固定轨道 CI 补算，见[第三根记录](../sa3/third_root.json)与[十轨道记录](../sa3/large/sa2-strings.json)。汇总表只填参与优化的根。`maxiter` 不填收敛能量。
- `raw_folder` 相对于集群实验根目录。`input_sha256`、`initial_sha256`、`log_sha256` 分别对应 `input.json`、`initial.bin` 和 `run.log`。每组原始 JSON 还记录其余波函数文件的摘要。

### [配对能量与能隙](comparisons.csv)

23 组对照均按 `test − reference` 给出带符号差值，单位 Eh。每个 SA2 对照核对 2 个能量与 1 个能隙，每个 SA3 对照核对 3 个能量与 3 个能隙。`checked` 为核对数，`failed` 为绝对差大于 $10^{-10}$ Eh 的项数，`failed_items` 列明超限对象。终值只用绝对容差，`abs_fallback` 恒为零。中间算子另行验收。比较不同初态和分支时，超限数只描述差异大小。按能量次序配对也不能替代多电子重叠分析。

- `ABCD` 在组内比较 CPU 和 GPU。`RHF-start`、`CAS-whitening` 在同一后端改变一个因素。
- `fixed-work` 校验起始轨道摘要和宏、微步数。它允许改变精度方案。
- `fixed-input` 用相同的 CPU D 轨道和白化积分比较两端 SA3。`independent-start` 至少有一方从原子初猜独立生成 RHF 和积分。两类比较须分别解读。

### [曲率与有限差分](curvature.csv)

9 组检验包含 2 个 SA2 分支代表、6 个收敛终点和 `alt-10@180` 这一个非驻点。`rotations` 是独立轨道旋转维数，`rms` 是复算轨道梯度，`fixed` 与 `relaxed` 是沿同一试探方向固定 CI 或允许 CI 响应的曲率，`residual` 为特征对残差。`fd_h` 在步长 $h$ 下重解 CI，用等权能量 $\bar E$ 做中心差分，单位为 Eh/rad²。

$$ \kappa_h=\frac{\bar E(+h)+\bar E(-h)-2\bar E(0)}{h^2}. $$

零位移也重解 CI。非驻点的负曲率不能判定收敛解是鞍点。正的最低搜索曲率也不能证明全局极小。详见[SA2 方法](../stability/method.md)、[三态检验](../sa3/stability/README.md)与[十轨道检验](../sa3/large/README.md)。

## 离线复核

在仓库根目录使用 Python 3.9 或更高版本和标准库即可。第一组命令核对 40 份输入记录和 3 份汇总表，再从 JSON 重建三表，与存档逐字节比较。程序还核对 SA 表中的共同字段、ABCD 的起点与积分摘要、轨迹步号、终值差和曲率符号。它保留原始验收失败项。

```bash
cd tools/gpu/research/casscf
sha256sum --quiet -c data/SHA256SUMS
python3 -B data/audit.py
```

在同一目录下，若可访问原始记录，追加下列命令可核对 142 份原始输入、日志和波函数文件，以及 GPU 输入中的精度开关。另存的副本写入新目录，已有目录不会被覆盖。

```bash
python3 -B data/audit.py --raw-root /home/cbwang/bagel-opt-gpu
out=$(mktemp -d)
python3 -B data/audit.py --export "$out/tables"
cmp "$out/tables/runs.csv" data/runs.csv
```

这些命令检查文件和数值记录的一致性。若要从波函数重新算重叠和响应，按[轨迹复算步骤](../sa3/reproduce.md)准备原始快照。若要生成普通能量输入，见[运行指南](../../../README.md#tpe-state-averaging-inputs)。
