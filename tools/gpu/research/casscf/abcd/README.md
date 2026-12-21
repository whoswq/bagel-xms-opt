# TPE 的 RHF 初态与 CASSCF 白化精度对照

[八组收敛结果与终态波函数比较](results.md)列出逐态能量、能隙、迭代数和耗时。另附[可复核数据](results.json)。

实验检验两个因素分别如何改变 CASSCF 轨迹。两个后端各自计算两份 RHF 初态，各自运行下表四组。只求态平均 CASSCF 能量。RHF 与 CAS 的运行时间分开，研究版还包含哈希和快照开销。

| 组别 | 本后端 RHF 轨道 | CASSCF 的 DF 白化 |
|---|---|---|
| A | 常规 FP64 | 常规 FP64 |
| B | 增强精度 | 常规 FP64 |
| C | 常规 FP64 | 增强精度 |
| D | 增强精度 | 增强精度 |

固定白化时比较 B−A、D−C，固定 RHF 时比较 C−A、D−B。CPU 与 GPU 同字母的比较包含两种后端的实现差异。中间分歧还需要结合轨道和 CI 波函数的[重叠分析](overlap.md)判断。只凭能量分离无法断定跳态或确定是哪一个算子所致。

## 固定条件

沿用[诊断输入](../diagnostic_inputs.json)中的 `ta` 合成构型和活性轨道编号。TPE，SA2-CAS(8,8)，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，778 个球谐 AO，2876 个辅助函数，84 个双占据轨道，活性轨道按 1 起始编号为 80、86、87、88、104、109、111、112。单重态 CSF 维数 1764。RHF 收敛阈值为 $10^{-10}$，轨道梯度 RMS 阈值为 $10^{-8}$，最多 300 个宏步。各组均使用 `casscf_opt.enabled=true`、`optimizer_model=auto`、投影 DF Hessian 和自适应微步数。控制器仍会根据迭代状态和计时作决策，宏步数和所选分支可变化。

[RHF 轨道导出](../rhf_orbitals.py)在活性空间重排之前保存全体原始 MO。[RHF 精度实验](../../rhf_precision.md)给出两端独立路径。CPU 采用 FP64 或谱分解配合补偿乘积，GPU 采用原生 FP64 或谱校正及 Ozaki II 白化。GPU 增强 RHF 还沿用该组的自适应选项。A/C、B/D 分别复用同一个文件，直接比较原始轨道与各自对应的文件，再比较同一起点重排后的 `initial.bin`。CPU 常规轨道也可从原基准 `start.archive` 与 `initial.bin` 逐字节核验后恢复。

## 控制 CASSCF 白化的方式

两端以同一套主机积分代码分别生成未经变换的度量矩阵 $J$ 和三中心积分 $B$。复算时核对维度、保留秩和白化方法。只保留 $\lambda_i>10^{-8}$ 的 2874 个方向。令 $J=U\Lambda U^\mathsf T$，$D_{ii}=\lambda_i^{-1/2}$，舍弃方向置零。

- 常规组构造 $M=UDU^\mathsf T$，计算 $L=MB$。CPU 用 DSYEV、DGEMM，GPU 用 cuSOLVER 的 DSYEVD、cuBLAS 的 DSYRK 与 DGEMM。
- CPU 增强组用相同的 DSYEV 求解器，分拆 $U^\mathsf T$ 与 $B$ 的高低位，先累加高位乘积，再加入两个余项，最后乘 $D$。实现见 [prepare.h](prepare.h)。
- GPU 增强组调用生产版 [refine_spectral](../../../../../src/df/cuda/metric.cuh) 以 20 模 Ozaki II 校正保留子空间，随后以 18 模计算 $V^\mathsf T B$，最后乘 $D$。$V$ 是校正后的向量矩阵。记录校正步数与残差，超限即退出。[gpu_white.cu](gpu_white.cu) 与生产版使用相同的受保护稠密乘积。若一个编码列也放不下，底层库可在 GPU 上改用补偿点积。

谱白化因子 $W=DU^\mathsf T$ 一般不对称。其等价性来自 $W^\mathsf T W=J^+$，从而 $L^\mathsf T L=B^\mathsf T J^+ B$。研究版将 $(B,M)$ 统一替换为 $(L,I)$，保证活性积分、闭壳层、Hessian 和半正则化都使用同一套 $L$。GPU 上将压缩的 $L$ 保留在显存中，禁止 CASSCF 的试探 FP32、自适应混合精度和迭代 Ozaki II。后续张量运算目标精度为 FP64。诊断程序要求 GPU 端获得驻留 DF 和 CI 后端，CPU 端获得打包 DF。

**对照范围**　生产版部分收缩先做 $BC$ 再左乘 $M$，本实验八组统一先算 $MB$ 再乘轨道矩阵 $C$。这两个次序在浮点下可以不同。对照原 CPU 存档的第 0 宏步，研究版 CPU A 的两态能量分别高 $8.165\times10^{-8}$、$8.244\times10^{-8}$ Eh，能隙高 $7.932\times10^{-10}$ Eh。原始 MO、常规 $M$ 的哈希均与旧记录吻合。解释结果时应使用本实验内部的对照，保留与旧基准的差值。

## 复现与进度

集群工作目录为 `$BAGEL_WORK/abcd-1220`。CPU 用物理核 0–7，GPU0 的主机线程用物理核 8–11。两条队列分开加锁，GPU 队列还持有 `$BAGEL_WORK/.gpu0.lock`。已启动的实验用现有 CUDA 编译对象增量链接，链接清单位于 `build/link.sh`。新建独立实验时可用 [build.sh](build.sh) 链接开启 CUDA、cuSOLVER、GEMMul8 的完整构建。按[初态导出流程](overlap.md#复算)准备 `rhf/` 后，在工作目录 `$study` 中运行。这里 `abc` 是仓库里本目录的绝对路径。

```bash
cd "$study"
bash "$abc/build.sh" "$CUDA_BUILD" build
```

核实 `rhf/` 下的四组输入、日志及轨道长度 4,842,272 字节。CSF 表路径由 `ta` 输入给出。重叠分析还需将任一组的 `snapshots/overlap.bin` 放在 `rhf/overlap.bin`。

在集群已有目录中仅需查看进度，使用 `python3 "$abc/summary.py"`。以下命令用于新实验或断点续跑。若某组进程报错，队列停止并保留日志，修复后重启对应队列。已成功且输入、运行条件、程序和 CSF 表的文件记录均与本次一致的组会跳过。文件记录包括名称、大小和修改时间。旧格式的已完成结果请保留并另建目录复测，未完成组会归档旧目录并从原 RHF 开始。

```bash
nohup python3 -u "$abc/queue.py" cpu --cores 0-7 </dev/null >>cpu-driver.log 2>&1 &
nohup python3 -u "$abc/queue.py" gpu --cores 8-11 </dev/null >>gpu-driver.log 2>&1 &
nohup python3 -u "$abc/summary.py" --json summary.json --watch 20 </dev/null >>summary.log 2>&1 &
```

[summary.py](summary.py) 定期原子更新 `summary.json`，全部完成或某个进程失败后退出。每组的 `run.log`、`status.json`、`input.json` 和 `snapshots/` 保存在 `cpu/A` 至 `gpu/D`。`runs` 的 `steps` 按原始宏步号记录试探态能量、轨道与 CI 残差、拒步、微步数、第一次 $\lambda\ne1$ 的微步和 `update` 中的最终步长、最大分量、$\lambda$、信赖域开关及半径。`tr=false` 也可能出现 $\lambda\ne1$。`pairs` 是同字母 CPU/GPU 的能量比较，`contrasts` 是同端单因素差，`cpu_A_minus_original` 对比旧基准。

正式能量取 `CAS_FINAL`（对应 BAGEL 返回的 `energy_` 和单组状态的 `before_semi`），半正则化之后的 `ABCD_FINAL` 仅作复核。按本次实验的原始门限，分别对 $E_0$、$E_1$ 和各端先算出的 $E_1-E_0$ 检查 $10^{-10}$ Eh 绝对误差。新运行的终值按[当前验收规范](../../../../../docs/gpu/VALIDATION.md)比较。中间宏步只统计诊断提示，双方试探分支不同的步另列。RHF 另按独立实验验收。`complete` 说明八组是否均完成，`integrity_issues` 必须为空才可解释精度比较。使用 [overlap.py](overlap.py) 复查态与轨道，见[分析说明](overlap.md)。
