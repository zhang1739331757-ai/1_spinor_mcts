# Presets and configuration · 预设与配置

[Quickstart](../README.md) · [Examples Guide](../examples/README.md) · [Reference](../examples/reference.md)

`spinor-simplify list-presets` lists 13 solver configurations and one training reference. Omit `--preset` to use `cascade_gnn_default` installed with the package.

`list-presets` 列出 13 套求解配置和 1 份训练参数参考。省略 `--preset` 即使用默认流程。按输入或目的选择即可。

| `simplify --preset` | When to use it / 适用场景 |
|---|---|
| `cascade_gnn_default` | Direct algebra, then learned GNN-MCTS when applicable / 通用流程，先直接化简，必要时启用 GNN-MCTS |
| `fast_tree_direct` | Trees, direct algebra only / 树振幅，直接化简 |
| `cascade_pole_bridge` | Multiple poles / 含多个极点的输入，增加 Mandelstam、极点分组与闭包工具 |
| `dynamic_dual_gnn` | Combined GNN-MCTS: Main GNN (`position_whole.pt`) with automatic switch to Lightweight GNNs (`bridge.pt` + `large.pt`) / 主网络 + 自动切换轻量级网络 |
| `dynamic_dual_gnn_practical` | High-throughput combined GNN-MCTS with target-blind early stop / 高吞吐动态切换（带紧凑度提前停止） |
| `dynamic_triple_gnn` | Optional experimental 3-stage router adding `macro_pole.pt` before Main GNN and Lightweight GNNs / 可选三阶段动态路由 |
| `dynamic_triple_uniform_control` | Equal-budget uniform MCTS control for dynamic routing (0 GNN forwards) / 动态路由等预算均匀对照 |
| `loop_cut_preprocess` | Multi-row cuts / 依输入中的参数和切割因子分块化简、重组 |
| `loop_infinity_closure` | Parametric three-loop cuts such as `list12` / 含外参的三圈切割，支持消参 |
| `cascade_uniform_control` | Uniform-prior MCTS control / 与默认搜索按相同预算作均匀先验对照 |
| `cascade_v4_gpu` | Main GNN-MCTS with automatic GPU selection and depth-4 lookahead / 自动选择推理设备，前瞻深度上限为 4 |
| `sixpoint_large_budget` | Extended search for difficult six-point trees / 困难六点树振幅的大预算搜索 |
| `three_loop_plateau_escape` | Extended Main GNN-MCTS for the 85-term three-loop plateau (`85 → 9` in ~54–71 s) / 三圈五点 85 项平台脱困预设 |

[`curriculum_training.json`](presets/curriculum_training.json) lists settings for generating data and training. Pass the desired values as options to `generate-curriculum` and `train`. 这份 JSON 供训练时查阅；两个训练命令通过各自的开关接收参数。

## Custom runs · 自定义运行

From the source root, copy a configuration, edit the copy, and pass it with `--config`. Explicit CLI overrides such as `--max-rounds` take precedence. 从源码根目录复制一份配置，修改后传给 `--config`；命令行上给出的预算优先。

```bash
cp configs/presets/cascade_gnn_default.json my_preset.json
spinor-simplify simplify --input examples/inputs/tree4_mhv.json --config my_preset.json --max-rounds 1
```

- **Runtime files / 生效位置** — The installed package loads its [presets and weights](../src/spinor_simplify/assets). This directory mirrors them. 安装包从自身的 `assets/` 加载内置预设和权重；改动本目录的副本后，用 `--config` 或 `--model-dir` 指向它。
- **Device / 设备** — `--device auto` uses an available in-process accelerator or CPU. For search, `--device auto_gpu` can also find a second Python with CUDA-enabled PyTorch on Linux. 运行 `doctor` 可查看当前解释器的设备和可发现的 CUDA Python。训练 CLI 可指定 `cpu`、`cuda`、`rocm` 或 `mps`，视当前 PyTorch 支持情况而定。
- **Model / 模型** — Supply a directory containing `position_whole.pt` with `--model-dir`. A matching entry in its `registry.json` supplies the expected SHA-256. 自训模型的目录可直接传给 `simplify --model-dir`。
- **Budgets / 预算** — `--max-rounds`, `--root-visits`, and `--horizon` set the rounds, visits per round, and lookahead. `--total-seconds` budgets solving, and `verify --seconds` budgets replay. 两步可分别计时。完整选项见 `spinor-simplify simplify --help`。
