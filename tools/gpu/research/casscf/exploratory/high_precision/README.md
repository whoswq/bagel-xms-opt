# CASSCF 的 FP64 诊断驱动

[构建脚本](build.sh)复用 [probe](../../../build.sh) 的对象文件，检查两次生成的求解器源码相同，再为 CASSCF 单独关闭 Ozaki II。RHF 计算保留输入中的设置。这个驱动用于[轨道快照](../oxirane_selection/README.md#复核)等诊断。

从仓库根目录执行以下命令。`build` 指向已编译好的 CUDA 构建目录，`work` 为绝对路径。两个输出子目录都必须尚未建立。

```bash
bash tools/gpu/research/build.sh "$build" "$work/diag" probe
bash tools/gpu/research/casscf/exploratory/high_precision/build.sh "$build" "$work/diag" "$work/high-build"
```

生成的可执行文件是 `$work/high-build/strict`。
