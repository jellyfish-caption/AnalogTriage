"""L0 极简脚手架对照臂(验证学姐"强模型用简单 agent"的假设)。

定位:retry 反馈机制的对照实验。baseline(L2)在失败后做一长串中介——
check_netlist 工作点检查、DC sweep、5 分支错误分类、各类错误模板、VLM 描述中转;
L0 把这些全砍掉,失败后只把【原始仿真输出 + 波形图直接】丢回主模型,一句"修它"。
初始 prompt 也用最小版(无 chain-of-thought、无 per-task 提示、无 bias 提示)。

与 baseline 的公平性:
  - 成功判据【完全一致】——都用同一个 problem_check/{type}.py 行为 testbench + 同一个 run_code,
    exit 0 = 起振/通过。只有"失败后喂回什么"和"初始 prompt"不同。
  - 因此 L0 vs L2 量到的是【脚手架繁简】的总效应(prompt+反馈一起简化,见报告"一阶近似"说明)。

集成方式:run.py 的 work() 顶部一个 flag 门控的惰性 import 早返回;--minimal_scaffold 关时
本文件根本不被 import,baseline 零影响。仅作用于 complex 任务(基础任务不受 flag 影响)。
"""
import os
import sys
import time
import shutil
import openai


BIAS_VOLTAGE = 2.5  # 与 baseline complex 任务一致(run.py: bias_voltage = 2.5)


def _minimal_prompt(task, input, output):
    """最小初始 prompt:只给任务 + I/O + opamp 工具可用性,不含任何 CoT/提示脚手架。"""
    return f"""You are an analog IC design expert. Design the following circuit in PySpice (ngspice).

Task: {task}
Input node(s): {input}
Output node(s): {output}

A ready-made op-amp subcircuit is available if useful:
    from opamp import *
    circuit.subcircuit(Opamp())
    circuit.X('1', 'Opamp', '<Vinp_node>', '<Vinn_node>', '<Vout_node>')

Write complete, runnable PySpice code: define `circuit = Circuit(...)`, add all devices, and end with `simulator = circuit.simulator()`. Put the final code in a single ```python ... ``` block."""


def _call(client, model, messages, temperature):
    """稳健 API 调用(同 baseline 的容错:脏响应/限流 → sleep 重试)。"""
    while True:
        try:
            comp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
            if comp is None or isinstance(comp, str) or comp.choices[0].message.content is None:
                time.sleep(30); continue
            return comp
        except openai.APIStatusError as e:
            print("APIStatusError:", e); time.sleep(30)


def minimal_work(task, input, output, task_id, it, task_type, normal_vout, testbench,
                 client, args, run_code, extract_code, encode_image):
    # 独立输出目录,带 _l0 后缀,绝不与 baseline 产物混淆
    model_dir = str(args.model).replace(":", "-").replace("/", "-") + "_l0"
    it_dir = os.path.join(model_dir, f"p{task_id}", str(it))
    os.makedirs(it_dir, exist_ok=True)
    shutil.copy("opamp.py", it_dir)  # complex 候选电路的 import 依赖

    testbench_tmpl = open(f"problem_check/{task_type}.py").read()

    total_tokens = total_prompt = total_completion = 0
    temperature = 1 if "gpt-5" in args.model else args.temperature

    messages = [
        {"role": "system", "content": "You are an analog integrated circuits expert."},
        {"role": "user", "content": _minimal_prompt(task, input, output)},
    ]

    comp = _call(client, args.model, messages, temperature)
    answer = comp.choices[0].message.content
    if hasattr(comp, "usage"):
        total_tokens += comp.usage.total_tokens
        total_prompt += comp.usage.prompt_tokens
        total_completion += comp.usage.completion_tokens

    success = False
    code_id = 0
    while code_id < args.num_of_retry:
        messages.append({"role": "assistant", "content": answer})

        empty_code_error, raw_code = extract_code(answer)
        if "simulator = circuit.simulator()" not in raw_code:
            raw_code += "\nsimulator = circuit.simulator()\n"

        # 组装 = 候选电路 + 行为 testbench(与 baseline complex 完全相同的判据)
        figure_path = os.path.join(it_dir, f"p{task_id}_{it}_{code_id}_figure")
        code = raw_code + "\n" + testbench_tmpl.replace("[FIGURE_PATH]", figure_path).replace("[BIAS_VOLTAGE]", str(BIAS_VOLTAGE))
        if "import math" not in code:
            code = "import math\n" + code
        code_path = os.path.join(it_dir, f"p{task_id}_{it}_{code_id}.py")
        with open(code_path, "w") as f:
            f.write(code)

        execution_error, simulation_error, execution_error_info, floating_node = run_code(code_path)

        if execution_error == 0 and simulation_error == 0:
            os.rename(code_path, code_path.rsplit(".", 1)[0] + "_success.py")
            success = True
            break

        # ---- L0 的全部"脚手架":原始输出 + 图直喂,一句修它。无分类/无模板/无描述中转 ----
        raw = execution_error_info.replace("Unsupported Ngspice version 38", "").replace("Unsupported Ngspice version 36", "")
        if empty_code_error == 1:
            raw = "No complete code found in your reply."
        fb_text = (f"The circuit failed. Raw simulator/runtime output:\n{raw}\n\n"
                   "Fix the circuit and output the complete corrected PySpice code in a single ```python block.")

        png = figure_path + ".png"
        if os.path.exists(png):  # 有波形图 → 直接把图喂给【主模型】(不经描述中转)
            fb_text = ("The circuit ran but its behavior is wrong; the attached image is the simulated output waveform.\n"
                       f"Raw output:\n{raw}\n\nDiagnose from the waveform + code and output the complete corrected PySpice code.")
            user_content = [
                {"type": "text", "text": fb_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encode_image(png)}", "detail": "auto"}},
            ]
        else:
            user_content = fb_text

        code_id += 1
        if code_id >= args.num_of_retry:
            break
        messages.append({"role": "user", "content": user_content})
        comp = _call(client, args.model, messages, temperature)
        answer = comp.choices[0].message.content
        if hasattr(comp, "usage"):
            total_tokens += comp.usage.total_tokens
            total_prompt += comp.usage.prompt_tokens
            total_completion += comp.usage.completion_tokens

    # 落盘:对话 + token + 成功标记(和 baseline 一样可被 collect 统计)
    with open(os.path.join(it_dir, f"p{task_id}_{it}_messages.txt"), "w") as f:
        f.write(str(messages))
    with open(os.path.join(it_dir, "token_summary_final.txt"), "w") as f:
        f.write(f"Task {task_id} it {it}  retries={code_id}  status={'Success' if success else 'Failed'}\n")
        f.write(f"Total tokens: {total_tokens}\nPrompt: {total_prompt}\nCompletion: {total_completion}\n")
    print(f"[L0] task {task_id} it {it}: {'SUCCESS' if success else 'FAIL'} after {code_id} retries, {total_tokens} tokens")
    return 0
