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
- `valence_overlaps` 给出活性轨道与单个 MINAO 函数的重叠平方。不同中心的函数可相互重叠，这些值的和不必等于 1。
- `source` 为 `frontier_fill` 且 `auto_filled` 为真时，该轨道由程序按能量补入。请结合投影权重和 Molden 文件判断其化学性质。

## 指定目标轨道

原子编号按输入顺序从 1 开始。方向向量使用分子坐标系，程序会将其归一化。`ao` 和 `pi` 通过 `atom`、`atoms` 或 `element` 三者之一指定原子。

- `ao` 按价层函数投影，例如 `{"type":"ao","atom":1,"orbital":"2px"}`。
- `pi` 按局部法向生成 p 轨道。可给出 `normal` 或由三个不共线原子定义的 `plane`。如[二苯乙烯](stilbene.json)和[四苯乙烯](tpe.json)所示，不同片段可分别指定局部平面。
- `lone_pair` 保留一个占据方向，例如 `{"type":"lone_pair","atom":2,"direction":[1,0,0]}`。默认使用纯 p 轨道。
- `sigma` 将两个指向对方的端点函数相加、相减，分别保留一个占据方向和一个虚方向。例如 `{"type":"sigma","atoms":[1,2],"hybrid":["sp2","1s"]}`。默认在重原子上用 `sp3`，在氢原子上用 `1s`。

孤对和键的 `hybrid` 支持 `p`、`sp`、`sp2`、`sp3`。键的两个端点可共用一个值，也可按原子顺序分别给出。[水](water.json)和[环氧乙烷](oxirane.json)的示例同时指定了孤对和两条键。

[内置的 MINAO 价层数据](../../src/wfn/active_guess/minao.inc)取自 [PySCF 2.15.1](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/gto/basis/minao.py)。可用函数为 H–He 的 1s、Li–Ne 的 2s、B–Ne 的 2p、Na–Ar 的 3s 和 Al–Ar 的 3p。p 函数按 `2px`、`2py`、`2pz` 等写法指定。目标中心使用赝势、缺少对应函数、方向退化、目标线性相关或必须保留的方向超出容量时，程序报错。

## 投影与轨道排序

对于 CAS($N,M$)，`nelec` 是正偶数 $N$，`nact` 是轨道数 $M$。程序在占据空间和虚空间中分别选择 $N/2$ 和 $M-N/2$ 个方向。先按输入顺序正交化并保留孤对、成键或反键方向，再对 `ao` 和 `pi` 目标做 [AVAS 投影](https://arxiv.org/abs/1701.07862)。

令 $C$ 为某一 RHF 轨道块，$Q$ 为已保留的正交方向，$S_{AT}$ 和 $S_{TT}$ 分别为同一构型下工作基组与目标函数的重叠矩阵、目标函数之间的重叠矩阵。程序对下式做奇异值分解。

$$ B=(I-QQ^T)C^T S_{AT}S_{TT}^{-1/2}. $$

奇异值的平方大于 `threshold`（默认 0.2）的方向进入候选空间。候选过多时，程序在候选空间中对角化收敛的 RHF Fock 矩阵，优先取能量最高的占据轨道和最低的虚轨道。名额不足时，在已选方向的正交补空间中按同样的能量顺序补足。

输出顺序依次为非活性双占轨道、活性占据轨道、活性虚轨道、外部虚轨道。分块旋转保持 RHF 密度和总能量不变。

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

单卡作业按 [GPU 指南](../../docs/gpu/REFERENCE.md)在分子块中启用 CUDA，接续 CASSCF 时需启用 `casscf_opt.enabled`。本目录的输入用于检查轨道，功能验证见[固定输入测试](../../tools/active_guess/README.md)。性能与最终能量验收统一见[单卡基准](../../tools/gpu/research/casscf/stable/README.md)。
