"""AnalogCoder-Pro 实验脚手架。

约定（保持实验不乱的三条铁律）：
1. baseline 永远不动：所有新行为在 run.py 里用 `if args.expN:` 包起来，默认关。
2. 一个实验 = 一个 flag + 一个模块 + 一个目录后缀：
     --exp3_routing  ↔  experiments/exp3_*.py  ↔  输出目录后缀 "_exp3"
3. 同一份代码跑 baseline 和变体（用 flag 切换，不用 git 分支）。

collect_results.py 负责扫描各模型输出目录、统计成功率，供复盘/可视化。
"""
