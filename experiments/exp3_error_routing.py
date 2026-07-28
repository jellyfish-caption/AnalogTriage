"""exp3：失败错误分流（Error Routing）。

动机：run.py 现在把"代码早崩（语法/运行时错）"和"能跑但行为不对"
一律归为 execution_error，用同一套（昂贵的）视觉反馈处理。本实验把两者分开：
  - 无波形图  → 代码在画图前就崩了 = 语法/运行时错 → 交给便宜的文本修复（step3）
  - 有波形图  → testbench 跑出了图但电路行为不对 = 行为错 → 走视觉/诊断（现有路）

分阶段落地（保持 run.py 改动极小、baseline 零影响）：
  - step2（本文件当前状态）：只“观察”——分类 + 写 route 标记文件，**不改任何反馈/行为**。
      目的：先量化“语法错 vs 行为错”各占多少，验证分流到底值不值得，再决定 step3 怎么修。
  - step3（后续）：把 on_execution_error 改成**返回反馈字符串**，并在 run.py 的
      execution_error 分支按 route 走不同修复逻辑（语法→便宜文本修复；行为→视觉诊断）。

run.py 里的钩子是惰性 import 的：删掉本文件也不影响 baseline（flag 关时根本不会 import）。
"""
import os


def classify(figure_path):
    """根据是否产出波形图，判定本次失败的类型。

    返回 'behavioral'（能跑出图但行为错）或 'syntax'（画图前就崩了，语法/运行时错）。
    """
    return "behavioral" if os.path.exists(figure_path) else "syntax"


def on_execution_error(it_dir, code_id, figure_path, execution_error_info):
    """step2：仅分类并把决策写进标记文件，不改变 run.py 的行为。

    产物：<it_dir>/exp3_route_<code_id>.txt，内容形如：
        route=syntax
        figure_exists=False
        error_head=<报错信息前几行>
    后续 collect 时可据此统计两类错误占比。
    """
    route = classify(figure_path)
    head = "\n".join((execution_error_info or "").splitlines()[:5])
    try:
        os.makedirs(it_dir, exist_ok=True)
        with open(os.path.join(it_dir, f"exp3_route_{code_id}.txt"), "w") as f:
            f.write(f"route={route}\n")
            f.write(f"figure_exists={os.path.exists(figure_path)}\n")
            f.write("error_head=\n")
            f.write(head + "\n")
    except OSError:
        pass
    return route
