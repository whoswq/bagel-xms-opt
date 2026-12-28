# 用 active_guess 构造 CASSCF 初始轨道

把 `active_guess` 放在闭壳层分子的 `hf` 块之后。RHF 收敛后，程序按给定的活性空间大小和轨道性质选择初始轨道。CPU 和单卡 GPU 都在 CPU 上以双精度选轨。省略此块即可使用 BAGEL 原有的轨道选择流程。

## 生成并检查初猜

从仓库根目录运行[萘的示例](naphthalene.json)。将 `BAGEL` 加入 `PATH` 后执行以下命令。

```bash
input="$PWD/examples/active_guess/naphthalene.json"
work=$(mktemp -d)
(cd "$work" && BAGEL "$input")
ls "$work"
```

该构型的分子平面是 $xy$ 平面。下列两个输入块按碳原子的面外 p 轨道选择 5 个占据轨道和 5 个虚轨道，并导出 Molden 文件。

```json
[
  {
    "title": "active_guess",
    "nelec": 10,
    "nact": 10,
    "threshold": 0.2,
    "targets": [{"type": "pi", "element": "C", "normal": [0, 0, 1]}],
    "diagnostics": "guess.json"
  },
  {"title": "print", "orbitals": true, "file": "guess.molden"}
]
```

日志中的 `ACTIVE_GUESS` 列出活性轨道。指定 `diagnostics` 后，JSON 还会记录完整的轨道次序、占据数、Fock 矩阵期望值（Hartree）、正交性和密度误差（Frobenius 范数）以及计算时间（秒）。

- `weight` 表示轨道投影到全部目标函数张成的空间后所得的权重。`leading_mos` 列出贡献最大的原始 RHF 轨道及其系数平方。
- `valence_overlaps` 列出活性轨道与 MINAO 函数或指定工作基函数的重叠平方，最多保留三项。函数之间可能不正交，这些值的和不必等于 1。
- `source` 为 `frontier_fill` 且 `auto_filled` 为真时，该轨道由程序按能量补入。请结合投影权重和 Molden 文件判断其化学性质。

## 指定目标轨道

原子编号按输入顺序从 1 开始。方向向量使用分子坐标系，程序会将其归一化。`ao`、`ao_shell` 和 `pi` 通过 `atom`、`atoms` 或 `element` 三者之一指定原子。

- `ao` 按价层函数投影，例如 `{"type":"ao","atom":1,"orbital":"2px"}`。
- `ao_shell` 从原子的实际轨道基组中选取整组球谐函数。`angular` 为角动量字母，`contractions` 为同一原子、同一角动量下从 1 开始的径向收缩序号。每一项都包含全部 $2l+1$ 个角向分量。只支持全电子中心和球谐基组。空列表、重复和越界序号均报错。
- `pi` 按局部法向生成 p 轨道。可给出 `normal` 或由三个不共线原子定义的 `plane`。如[二苯乙烯](stilbene.json)和[四苯乙烯](tpe.json)所示，不同片段可分别指定局部平面。
- `lone_pair` 保留一个占据方向，例如 `{"type":"lone_pair","atom":2,"direction":[1,0,0]}`。默认使用纯 p 轨道。
- `sigma` 将两个指向对方的端点函数相加、相减，分别保留一个占据方向和一个虚方向。例如 `{"type":"sigma","atoms":[1,2],"hybrid":["sp2","1s"]}`。默认在重原子上用 `sp3`，在氢原子上用 `1s`。

孤对和键的 `hybrid` 支持 `p`、`sp`、`sp2`、`sp3`。键的两个端点可共用一个值，也可按原子顺序分别给出。[水](water.json)和[环氧乙烷](oxirane.json)的示例同时指定了孤对和两条键。

[内置的 MINAO 价层数据](../../src/wfn/active_guess/minao.inc)取自 [PySCF 2.15.1](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/gto/basis/minao.py)。可用函数为 H–He 的 1s、Li–Ne 的 2s、B–Ne 的 2p、Na–Ar 的 3s 和 Al–Ar 的 3p。p 函数按 `2px`、`2py`、`2pz` 等写法指定。目标中心使用赝势、缺少对应函数、方向退化、目标线性相关或必须保留的方向超出容量时，程序报错。

## 投影与轨道排序

对于闭壳层 CAS($N,M$)，`nelec` 是正偶数 $N$，`nact` 是轨道数 $M$。程序在占据空间和虚空间中分别选择 $N/2$ 和 $M-N/2$ 个方向。先按输入顺序正交化并保留孤对、成键或反键方向，再对 `ao`、`ao_shell` 和 `pi` 目标做 [AVAS 投影](https://arxiv.org/abs/1701.07862)。

令 $C$ 为某一 RHF 轨道块，$Q$ 为已保留的正交方向，$S_{AT}$ 和 $S_{TT}$ 分别为同一构型下工作基组与目标函数的重叠矩阵、目标函数之间的重叠矩阵。程序对下式做奇异值分解。

$$ B=(I-QQ^T)C^T S_{AT}S_{TT}^{-1/2}. $$

奇异值的平方大于 `threshold`（默认 0.2）的方向进入候选空间。`selection` 控制两种选取方式。

- `frontier` 为默认值。候选过多时，程序在候选空间中对角化收敛的 RHF Fock 矩阵，优先取能量最高的占据轨道和最低的虚轨道。候选不足时，在已选方向的正交补空间中按同样的能量顺序补足。
- `projection` 按投影权重从高到低取满各块余下的名额。候选不足，或截断处两个相邻权重相差不超过 $10^{-10}$ 时，程序报错。请检查目标函数、阈值和所需轨道数，避免只保留一组简并方向中的一部分。

输出顺序依次为非活性双占轨道、活性占据轨道、活性虚轨道、外部虚轨道。分块旋转保持 RHF 密度和总能量不变。

## 过渡金属的两套 d 轨道

以 $[\mathrm{Co}(\mathrm{NH}_3)_6]^{3+}$ 为例，设 Co 排在第 1 位，使用 [cc-pVTZ](../../src/basis/cc-pvtz.json)，N 和 H 使用 cc-pVDZ，辅助基组使用 [TZVPP-JKFIT](../../src/basis/tzvpp-jkfit.json)。在 `hf` 中设 `"charge": 3`，后接以下选轨块。

```json
{
  "title": "active_guess",
  "nelec": 10,
  "nact": 12,
  "selection": "projection",
  "threshold": 0.05,
  "targets": [{"type": "ao_shell", "atom": 1, "angular": "d", "contractions": [1, 2]}],
  "diagnostics": "guess.json"
}
```

两套径向收缩给出十个 d 型目标函数。分别投影到占据和虚空间后，同一个目标在两块中都可能有分量。此处从 42 个双占轨道中选 5 个，再从虚空间选 7 个，剩下 37 个非活性双占轨道。诊断中的 `1/d[2].3` 表示第 1 个原子的第 2 个 d 收缩的第 3 个球谐分量。更换基组时需重新核对收缩顺序。

收缩序号只规定投影函数。请联合检查初猜、优化后的轨道和态平均自然占据数，确认活性空间保留一对 Co–N σ 成键轨道、三条以 Co 3d 为主的 $t_{2g}$ 轨道、一对 $e_g^*$ 反键轨道和五条 d 型相关轨道。

### 六氨合钴(III) 的七态单点

[完整输入](co_nh3_6_sa7.json)采用孤立离子模型。六个 N 位于坐标轴上，Co–N 为 1.963 Å，N–H 为 1.020 Å，未优化几何。CoN₆ 为正八面体，计入氢后全分子为 $D_{3d}$。等权平均七个单重态，随后用 SS-SR XMS-CASPT2 求能量，虚移 0.2 Eh。冻结 Co 的 1s、2s、2p 和六个 N 的 1s，共 11 个轨道，Co 的 3s 和 3p 参与微扰相关。

这是单独的选轨示例。使用[开启 CUDA 和 SMITH 的构建](../../docs/gpu/DEVELOPMENT.md#构建)，在仓库根目录准备 CSF 表和输入。示例在 CPU 上计算积分和 RHF，在方法块启用单卡 FP64，便于保存前后两套轨道。

```bash
mkdir -p .local/experiments
run=$(mktemp -d "$PWD/.local/experiments/co-sa7.XXXXXXXX")
cp examples/active_guess/co_nh3_6_sa7.json "$run/input.json"
OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py \
  --nelec 10 --norb 12 --out "$run/cas10-12.bgcsf"
(
  cd "$run" || exit 1
  flock "$BAGEL_WORK/.gpu0.lock" "$BAGEL_GPU_BINARY" input.json >run.log 2>&1
  grep -E 'ACTIVE_GUESS|CAS_THRESH|CAS_RESULT|CASPT2_STATE |CASPT2_ENERGY_FULLPREC|ERROR:' run.log
)
```

`guess.json` 和 `guess.molden` 记录初猜，`final.molden` 提供优化后的轨道。请在 `casscf.log` 最后一组 `natural occupation numbers` 中读取态平均占据数。检查 `run.log` 中七个 `CASPT2_STATE` 均已收敛，再从七条 `CASPT2_ENERGY_FULLPREC` 提取总能量。比较两组配体场激发时，应同时核实组态和组内简并，避免仅按根序归属。

### 用同一份参考比较两种内收缩

沿用上面准备好的输入和 CSF 表。在新的工作目录中单独保存七态参考，两次读取同一归档。两份 SMITH 输入只改变 `sssr`，均保留虚移和收敛阈值。分开运行时无法沿用前一进程的三中心积分缓存。MS-MR 使用[逐根求解](../../docs/gpu/caspt2/AMPLITUDES.md#ms-mr-逐根求能)，须为联合子空间留出足够的主存。

```bash
compare=$(mktemp -d "$PWD/.local/experiments/co-compare.XXXXXXXX")
ln -s "$run/cas10-12.bgcsf" "$compare/cas10-12.bgcsf"
(
  set -e
  python3 -B -m tools.gpu.research.caspt2.paired prepare "$run/input.json" "$compare"
  (
    cd "$compare"
    for job in reference sssr msmr; do
      flock "$BAGEL_WORK/.gpu0.lock" "$BAGEL_GPU_BINARY" "$job.json" >"$job.log" 2>&1
      if grep -q 'ERROR:' "$job.log"; then exit 1; fi
      grep -E 'CAS_RESULT|MSMR_|CASPT2_STATE |CASPT2_ENERGY_FULLPREC' "$job.log"
    done
  )
  python3 -B -m tools.gpu.research.caspt2.paired report "$run/input.json" "$compare" > "$compare/energies.csv"
)
```

[成对重启工具](../../tools/gpu/research/caspt2/paired.py)的 `prepare` 会保留原始计算条件，显式使用正交基，关闭跨进程无法复用的 DF 缓存。它拒绝覆盖已有输入、日志和参考归档。仅复核已有数据时，从仓库根目录执行上面的 `report` 命令即可。脚本检查输入、参考态收敛、每个目标的残差和最终谱。若启用了 MS-MR 联合振幅作用，还检查全部态对的残差、求精或回退记录。

`energies.csv` 中两种收缩各列七行，包括按能量排序的总能量、相对本方法基态的能差（均为 Eh）和该次求解的最大 T 残差。T 方程的目标编号和对角化后的根序可以不同。参见[简并态的比较方法](../../docs/gpu/caspt2/FLOW.md#比较两种内收缩的能量)。

### 单卡计算含 g 函数的积分

沿用上面的 CSF 表，在另一个工作目录启用[设备积分](../../docs/gpu/rhf/DF.md#角动量范围与核验)和驻留 RHF。驻留流程省去两处 Molden 输出，使用分子级 GPU 配置。几何、基组、选轨和收敛阈值均沿用原输入。

```bash
gpu_run=$(mktemp -d "$PWD/.local/experiments/co-gpu.XXXXXXXX")
ln -s "$run/cas10-12.bgcsf" "$gpu_run/cas10-12.bgcsf"
python3 - "$run/input.json" >"$gpu_run/input.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    blocks = [b for b in json.load(f)["bagel"] if b["title"] != "print"]
blocks[0]["gpu"] = dict(enabled=True, device=0, profile=True, integrals=True,
                        pipeline=True, resident_scf=True, precision="fp64",
                        reuse_cas_df=True, memory_fraction=0.95)
next(b for b in blocks if b["title"] == "casscf")["casscf_opt"].pop("gpu")
print(json.dumps(dict(bagel=blocks), indent=2))
PY
(
  cd "$gpu_run" || exit 1
  flock "$BAGEL_WORK/.gpu0.lock" "$BAGEL_GPU_BINARY" input.json >run.log 2>&1
  grep -E 'RHF_RESULT|CAS_RESULT|CASPT2_STATE |CASPT2_ENERGY_FULLPREC|ERROR:' run.log
)
```

在这组几何中，两个三重母项各分为一个单重分量和一个二重分量。若 SS-SR 的二重分量进一步分裂，需检查[简并参考态旋转](../../docs/gpu/caspt2/AMPLITUDES.md#参考态与内收缩)。不同积分路径可改变简并对的取向，不能仅用逐根能差判断积分精度。另用相同密度逐项核对积分和 J、K、F。

## 保存或接续 CASSCF

在示例的 `bagel` 数组末尾可按需追加下列输入块。只需接续计算时可省略 `print` 和 `save_ref`。

```json
[
  {"title": "save_ref", "file": "start"},
  {
    "title": "casscf",
    "nstate": 3,
    "nspin": 0,
    "thresh": 1e-10,
    "maxiter": 200,
    "thresh_fci": 1e-10,
    "maxiter_fci": 100,
    "thresh_micro": 1e-10,
    "thresh_microstep": 1e-4,
    "maxiter_micro": 100,
    "casscf_opt": {"enabled": true}
  }
]
```

同一作业内，CASSCF 继承 `nact` 和 RHF 电荷，`nclosed` 等于 RHF 电子对数减去 $N/2$。例如单正离子的电荷在 `hf` 块中设置为 `"charge": 1`。若在 CASSCF 中显式给出这些值，它们必须一致。手动 `active` 列表、CASSCF 重启和外部 RDM 与本初猜互斥。另起 CPU 作业加载 `start.archive` 时，须在 CASSCF 中明确给出活性空间和电荷。

单卡作业按 [GPU 指南](../../docs/gpu/common/DISPATCH.md)在分子块中启用 CUDA，接续 CASSCF 时需启用 `casscf_opt.enabled`。本目录的输入用于检查轨道，功能验证见[固定输入测试](../../tools/active_guess/README.md)。性能与最终能量验收统一见[单卡基准](../../docs/gpu/BENCHMARK.md)。
