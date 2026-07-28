"""exp4: 把 behavioral 失败的 VLM 步从『代码盲 + 只描述』升级为『代码可见 + CoT 诊断』。

架构 = V4(独立诊断调用 → 推理文字 → 主循环):
  - 与 baseline 的 VLM 步【同模型、同位置、同多模态调用机制】,唯一变量 = prompt。
  - baseline: vlm_debug_prompt.md(代码盲 + 明令禁止推理,只描述波形)。
  - exp4    : exp4_diagnose_prompt.md(喂入候选电路 raw_code + 解禁推理,输出 Observation/Diagnosis/Targeted Fix)。
  - 诊断文字仍按原路并入 execution_error_info → 喂回主模型(主模型不看图,看的是『推理后的诊断』而非『干描述』)。

这一步也是 exp6(假设)/exp10(工具接地)未来要挂载的诊断阶段。
run.py 里 flag 门控 + 惰性 import;--exp4_cot 关时本文件不被加载,baseline 零影响。
"""
import os

_PROMPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp4_diagnose_prompt.md")


def build_prompt(task, normal_vout, testbench, raw_code):
    """填充 exp4 诊断 prompt。raw_code = 候选电路代码(不含 testbench)。"""
    tmpl = open(_PROMPT_PATH, "r").read()
    return (tmpl
            .replace("[TASK]", str(task))
            .replace("[NORMAL_VOUT]", str(normal_vout))
            .replace("[TESTBENCH]", str(testbench))
            .replace("[CODE]", str(raw_code)))
