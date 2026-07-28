from openai import OpenAI
import openai
import argparse
import json
import re
import os
import subprocess
import time
import pandas as pd
import sys
import shutil

import base64

# 自动加载项目根目录下的 .env 文件（隔离 API 密钥，已被 .gitignore 排除）
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gpt-5-mini")
parser.add_argument('--temperature', type=float, default=0.5)
parser.add_argument('--num_per_task', type=int, default=30)
parser.add_argument('--num_of_retry', type=int, default=3)
parser.add_argument("--num_of_done", type=int, default=0)
parser.add_argument("--task_id", type=int, default=1)
parser.add_argument("--ngspice", action="store_true", default=False)
parser.add_argument("--no_prompt", action="store_true", default=False)
parser.add_argument("--no_tool", action="store_true", default=False)
parser.add_argument("--no_context", action="store_true", default=False)
parser.add_argument("--no_chain", action="store_true", default=False)
parser.add_argument("--retrieval", action="store_true", default=False)
parser.add_argument("--port", type=int, default=5000)
parser.add_argument("--no_vlm", action="store_true")
parser.add_argument("--api_key", type=str, default=None, help="API key (or set OPENAI_API_KEY)")
parser.add_argument("--base_url", type=str, default=None, help="API base URL (or set OPENAI_BASE_URL)")
parser.add_argument("--output_suffix", type=str, default="",
                    help="Append a custom suffix to the output directory name so reruns do not overwrite prior artifacts.")
# --- 实验开关（默认关 = baseline 行为不变；输出落到独立目录后缀，见下方 model_dir）---
parser.add_argument("--exp3_routing", action="store_true", default=False,
                    help="exp3: 失败错误分流（语法/运行时错 vs 行为错），逻辑见 experiments/exp3_error_routing.py")
parser.add_argument("--minimal_scaffold", action="store_true", default=False,
                    help="L0 极简脚手架对照臂（仅 complex 任务）：砍掉所有失败反馈中介，原始输出+图直喂主模型。逻辑见 experiments/exp_minimal_scaffold.py")
parser.add_argument("--exp4_cot", action="store_true", default=False,
                    help="exp4: 把 behavioral 失败的 VLM 步从『代码盲+只描述』升级为『代码可见+CoT 诊断』（同模型同位置，唯一变量=诊断 prompt）。逻辑见 experiments/exp4_cot.py")
parser.add_argument("--exp4_op_cot", action="store_true", default=False,
                    help="exp4 推广到 basic 任务：把 check_netlist 的『模板化工作点警告』升级为『代码可见+工作点文本 CoT 诊断』（无需图）。逻辑见 experiments/exp4_cot.py")
parser.add_argument("--exp6", action="store_true", default=False,
                    help="exp6 假设模型(predict-verify)：生成前让模型预测每器件工作区，op-point 失败时把模板警告换成『预测vs实测 reconcile + DKI + plan-anchor』。仅 basic 任务，成功判据沿用 check_function。逻辑见 experiments/exp6.py")
parser.add_argument("--exp6_no_dki", action="store_true", default=False,
                    help="exp6 消融：关掉 DKI 偏置 playbook（只给预测vs实测，不给领域知识），用于隔离 reconcile 本身 vs 领域知识的贡献。")
parser.add_argument("--exp6_fb_only", action="store_true", default=False,
                    help="exp6 消融：去掉 hook①（不强制生成前出假设），只保留 hook④ 的『实测工作点表 + DKI』反馈。= exp6 减去 hook①，用于隔离『塌缩式强制自我预测』的代价（对照 baseline / 完整 exp6）。逻辑见 experiments/exp6.py")
parser.add_argument("--exp10_route", action="store_true", default=False,
                    help="exp10: 失败后先做冻结拓扑数值修复/分流。A 直接落地数值修复；A_proxy_only 走轻结构改；B 走重结构改。默认关闭，不改变 baseline。")
parser.add_argument("--cx_structured_fusion", action="store_true", default=False,
                    help="Complex-B structured fusion: VLM must cite exp10 transient facts and propose a concrete, verifiable structural edit. Requires --exp10_route and VLM enabled.")
parser.add_argument("--cx_route_payload_all_errors", action="store_true", default=False,
                    help="Complex-B treatment audit: append the raw route payload after either execution_error or simulation_error. Requires --exp10_route.")
parser.add_argument("--cx_raw_transient_payload", action="store_true", default=False,
                    help="Complex Path-B workflow: replace checker-derived scalar facts with bounded raw transient traces refreshed after each failed retry candidate. Requires --no_vlm and --exp10_route.")
parser.add_argument("--cx_human_payload", default=None,
                    help="Completed human-oracle JSON for this frozen Complex-B case. Requires --no_vlm, --exp10_route, and --cx_route_payload_all_errors.")
parser.add_argument("--seed_round0_answer", default=None,
                    help="exp10 同起点对照:用指定文件(存好的 output.txt/答案)当 round0,跳过 LLM 初次生成 → vanilla/routed 从同一失败候选分叉。默认关。")
parser.add_argument("--run_tag", default="",
                    help="给 model_dir 追加后缀以隔离实验产物(如 _p0_seed9_routed),避免覆盖历史数据。默认空=不隔离。")
parser.add_argument("--use_fixed_checker", action="store_true", default=False,
                    help="run 的 check_function 对 CurrentMirror 用审计修正版 CurrentMirror_fixed.py。让对照两臂在同一正确 oracle 上终止。默认关=官方。")
parser.add_argument("--function_first", action="store_true", default=False,
                    help="公平对照(2026-07-10):即使 op-point warning 触发,也仍跑 check_function;过则判成功。"
                         "修 warning 门假杀功能正确电路的 bug。exp10-T0 的 Tier-0 红利同样喂给 baseline,隔离'路由'的真增量。")

args = parser.parse_args()
if args.cx_structured_fusion and (not args.exp10_route or args.no_vlm):
    parser.error("--cx_structured_fusion requires --exp10_route and VLM enabled")
if args.cx_route_payload_all_errors and not args.exp10_route:
    parser.error("--cx_route_payload_all_errors requires --exp10_route")
if args.cx_raw_transient_payload and (
        not args.no_vlm or not args.exp10_route):
    parser.error(
        "--cx_raw_transient_payload requires --no_vlm and --exp10_route"
    )
if args.cx_human_payload and (
        not args.no_vlm or not args.exp10_route or not args.cx_route_payload_all_errors):
    parser.error(
        "--cx_human_payload requires --no_vlm, --exp10_route, and "
        "--cx_route_payload_all_errors"
    )
args.api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")

if "gpt-5" in args.model:
    args.temperature = 1
if args.task_id > 50:
    args.temperature += 0.3

complex_task_type = ['Oscillator', 'Integrator', 'Differentiator', 'OscillatorFFT',
                     'Adder', 'Subtractor', 'Schmitt', 'VCO', 'PLL', 'Comparator',
                     'Mixer',
                     'BandPass', 'BandStop', 'LowPass', 'HighPass'
                     ]
bias_usage = "Please increase the gain as much as possible to maintain oscillation."


dc_sweep_template = open("dc_sweep_template.py", "r").read()

pyspice_template = """
try:
    analysis = simulator.operating_point()
    fopen = open("[OP_PATH]", "w")
    for node in analysis.nodes.values(): 
        fopen.write(f"{str(node)}\\t{float(analysis[str(node)][0]):.6f}\\n")
    fopen.close()
except Exception as e:
    print("Analysis failed due to an error:")
    print(str(e))
"""


output_netlist_template = """
source = str(circuit)
print(source)
"""

import_template = """
from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
"""


sin_voltage_source_template = """
circuit.SinusoidalVoltageSource('sin', 'Vin', circuit.gnd, 
    ac_magnitude=1@u_nV, dc_offset={0}, amplitude=1@u_nV, offset={0})
"""


optimize_template = open("optimize_template.md", "r").read()
global client


client = OpenAI(api_key=args.api_key, base_url=args.base_url)

client_vlm = None
vlm_model = args.model
if not args.no_vlm:
    client_vlm = OpenAI(api_key=args.api_key, base_url=args.base_url)


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_code(generated_content):
    empty_code_error = 0
    assert generated_content != "", "generated_content is empty"
    regex = r"```.*?\n(.*?)```"
    matches = list(re.finditer(regex, generated_content, re.DOTALL))
    
    if not matches:
        empty_code_error = 1
        return empty_code_error, ""

    last_match = matches[-1]
    
    try:
        code = last_match.group(1)
        code = "\n".join([line for line in code.split("\n") if len(line.strip()) > 0])
    except:
        code = ""
        empty_code_error = 1
        return empty_code_error, code

    if not args.ngspice:
        if "from PySpice.Spice.Netlist import Circuit" not in code:
            code = "from PySpice.Spice.Netlist import Circuit\n" + code
        if "from PySpice.Unit import *" not in code:
            code = "from PySpice.Unit import *\n" + code
        
    new_code = ""
    for line in code.split("\n"):
        new_code += line + "\n"
        if "circuit.simulator()" in line:
            break

    return empty_code_error, new_code

def run_code(file):
    simulation_error = 0
    execution_error = 0
    execution_error_info = ""
    floating_node = ""
    run_code.last_result = {
        "state": "UNKNOWN",
        "returncode": None,
        "source": "run_code",
    }
    try:
        result = subprocess.run(["python", "-u", file], check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, env=os.environ.copy())
        if len(result.stdout.split("\n")) >= 2 and ("failed" in result.stdout.split("\n")[-2] or "failed" in result.stdout.split("\n")[-1]):
            if len(result.stdout.split("\n")) >= 2:
                if "check node" in result.stdout.split("\n")[1]:
                    # print("simulation error, check node")
                    simulation_error = 1
                    floating_node = result.stdout.split("\n")[1].split()[-1]
                    # print("floating_node", floating_node)
                else:
                    execution_error = 1
                    if "ERROR" in result.stdout.split("\n")[1]:
                        execution_error_info = "ERROR" + result.stdout.split("\n")[1].split("ERROR")[-1]
                    elif "Error" in result.stdout.split("\n")[1]:
                        execution_error_info = "Error" + result.stdout.split("\n")[1].split("Error")[-1]
                    if len(result.stdout.split("\n"))>=3 and "ERROR" in result.stdout.split("\n")[2]:
                        execution_error_info += "\nERROR" + result.stdout.split("\n")[2].split("ERROR")[-1]
                    elif len(result.stdout.split("\n"))>=3 and "Error" in result.stdout.split("\n")[2]:
                        execution_error_info += "\nError" + result.stdout.split("\n")[2].split("Error")[-1]
                    if len(result.stdout.split("\n"))>=4 and "ERROR" in result.stdout.split("\n")[3]:
                        execution_error_info += "\nERROR" + result.stdout.split("\n")[3].split("ERROR")[-1]
                    elif len(result.stdout.split("\n"))>=4 and "Error" in result.stdout.split("\n")[3]:
                        execution_error_info += "\nError" + result.stdout.split("\n")[3].split("Error")[-1]
            if len(result.stderr.split("\n")) >= 2:
                if "check node" in result.stderr.split("\n")[1]:
                    simulation_error = 1
                    floating_node = result.stderr.split("\n")[1].split()[-1]
                else:
                    execution_error = 1
                    if "ERROR" in result.stderr.split("\n")[1]:
                        execution_error_info = "ERROR" + result.stderr.split("\n")[1].split("ERROR")[-1]
                    elif "Error" in result.stderr.split("\n")[1]:
                        execution_error_info = "Error" + result.stderr.split("\n")[1].split("Error")[-1]
                    if len(result.stdout.split("\n"))>=3 and "ERROR" in result.stderr.split("\n")[2]:
                        execution_error_info += "\nERROR" + result.stderr.split("\n")[2].split("ERROR")[-1]
                    elif len(result.stdout.split("\n"))>=3 and "Error" in result.stdout.split("\n")[2]:
                        execution_error_info += "\nError" + result.stdout.split("\n")[2].split("Error")[-1]
                    if len(result.stdout.split("\n"))>=4 and "ERROR" in result.stderr.split("\n")[3]:
                        execution_error_info += "\nERROR" + result.stderr.split("\n")[3].split("ERROR")[-1]
                    elif len(result.stdout.split("\n"))>=4 and "Error" in result.stderr.split("\n")[3]:
                        execution_error_info += "\nError" + result.stderr.split("\n")[3].split("Error")[-1]
            if simulation_error == 1:
                execution_error = 0
            if execution_error_info == "" and execution_error == 1:
                execution_error_info = "Simulation failed."
        code_content = open(file, "r").read()
        if "circuit.X" in code_content:
            execution_error_info += "\nPlease avoid using the subcircuit (X) in the code."
        if "error" in result.stdout.lower() and not "<<NAN, error".lower() in result.stdout.lower() and simulation_error == 0:
            execution_error = 1
            execution_error_info = result.stdout + result.stderr
        if simulation_error == 1:
            _state = "SIMULATION_ERROR"
        elif execution_error == 1:
            _state = "RUNTIME_ERROR"
        else:
            _state = "PASS"
        run_code.last_result = {
            "state": _state,
            "returncode": int(result.returncode),
            "source": "run_code",
        }
        return execution_error, simulation_error, execution_error_info, floating_node
    except subprocess.CalledProcessError as e:
        print(f"error when running: {e}")
        print("stderr", e.stderr, file=sys.stderr)
        if "failed" in e.stdout:
            if len(e.stderr.split("\n")) >= 2:
                if "check node" in e.stderr.split("\n")[1]:
                    simulation_error = 1
                    floating_node = e.stderr.split("\n")[1].split()[-1]
        execution_error = 1
        
        execution_error_info = e.stdout + e.stderr
        if simulation_error == 1:
            execution_error = 0
            execution_error_info = "Simulation failed."
        run_code.last_result = {
            "state": (
                "SIMULATION_ERROR"
                if simulation_error == 1
                else ("CHECKER_FAIL" if int(e.returncode) == 2 else "RUNTIME_ERROR")
            ),
            "returncode": int(e.returncode),
            "source": "run_code",
        }
        return execution_error, simulation_error, execution_error_info, floating_node
    except subprocess.TimeoutExpired:
        print(f"Time out error when running code.")
        execution_error = 1
        execution_error_info = "Time out error when running code.\n"
        execution_error_info = "Suggestion: Avoid letting users input in Python code.\n"
        run_code.last_result = {
            "state": "TIMEOUT_ERROR",
            "returncode": None,
            "source": "run_code",
        }
        return execution_error, simulation_error, execution_error_info, floating_node




def check_netlist(netlist_path, operating_point_path, input, output, task_id, task_type, optimize = False):
    warning = 0
    warning_message = ""
    if not os.path.exists(operating_point_path):
        return 0, ""
    fopen_op = open(operating_point_path, 'r').read()
    for input_node in input.split(", "):
        if input_node.lower() not in fopen_op.lower():
            warning_message += "The given input node ({}) is not found in the netlist.\n".format(input_node)
            warning = 1
    for output_node in output.split(", "):
        if output_node.lower() not in fopen_op.lower():
            warning_message += "The given output node ({}) is not found in the netlist.\n".format(output_node)
            warning = 1

    if warning == 1:
        warning_message += "Suggestion: You can replace the nodes actually used for input/output with the given names. Please rewrite the corrected complete code.\n"

    if task_type == "Inverter":
        return warning, warning_message
    vdd_voltage = 5.0
    vinn_voltage = 1.0
    vinp_voltage = 1.0
    for line in fopen_op.split("\n"):
        line = line.lower()
        if line.startswith("vdd"):
            vdd_voltage = float(line.split("\t")[-1])
        if line.startswith("vinn"):
            vinn_voltage = float(line.split("\t")[-1])
        if line.startswith("vinp"):
            vinp_voltage = float(line.split("\t")[-1])
    
    if vinn_voltage != vinp_voltage:
        warning_message += "The given input voltages of Vinn and Vinp are not equal.\n"
        warning = 1
        warning_message += "Suggestion: Please make sure the input voltages are equal.\n"
    
    fopen_netlist = open(netlist_path, 'r')
    voltages = {}
    for line in fopen_op.split("\n"):
        if line.strip() == "":
            continue
        node, voltage = line.split()
        voltages[node] = float(voltage)
    voltages["0"] = 0
    voltages["gnd"] = 0

    vthn = 0.5
    vthp = 0.5

    if optimize:
        vthn = 0.01
        vthp = 0.01
    miller_node_1 = None
    miller_node_2 = None
    resistance_exist = 0
    has_diodeload = 0
    first_stage_out = None
    for line in fopen_netlist.readlines():
        if line.startswith('.'):
            continue
        if line.startswith("C"):
            if task_id == 9:
                miller_node_1 = line.split()[1].lower()
                miller_node_2 = line.split()[2].lower()
        if line.startswith("R"):
            resistance_exist = 1
        if line.startswith("M"):
            name, drain, gate, source, bulk, model = line.split()[:6]
            name = name[1:]
            drain = drain.lower()
            source = source.lower()
            bulk = bulk.lower()
            gate = gate.lower()
            mos_type = "NMOS" if "nmos" in model.lower() else "PMOS"
            if task_id == 4:
                if drain == "vin" or gate == "vin":
                    warning_message += (f"For a common-gate amplifier, the vin should be connected to source.\n")
                    warning_message += (f"Suggestion: Please connect the vin to the source node.\n")
                    warning = 1
            elif task_id == 3:
                if drain == "vout" or gate == "vout":
                    warning_message += (f"For a common-drain amplifier, the vout should be connected to source.\n")
                    warning_message += (f"Suggestion: Please connect the vout to the source node.\n")
                    warning = 1
            elif task_id == 10:
                if gate == drain:
                    has_diodeload = 1
                    
            elif task_id == 9:
                if gate == "vin":
                    first_stage_out = drain
            
            if mos_type == "NMOS":
                vds_error = 0
                if voltages[drain] == 0.0:
                    if drain.lower() == "0" or drain.lower() == "gnd":
                        warning_message += (f"Suggetions: Please avoid connect {mos_type} {name} drain to the ground.\n")
                    else:
                        vds_error = 1
                        warning_message += (f"For {mos_type} {name}, the drain node ({drain}) voltage is 0.\n")
                elif voltages[drain] < voltages[source]:
                    vds_error = 1
                    warning_message += (f"For {mos_type} {name}, the drain node ({drain}) voltage is lower than the source node ({source}) voltage.\n")
                if vds_error == 1:
                    warning_message += (f"Suggestion: Please set {mos_type} {name} with an activated state and make sure V_DS > V_GS - V_TH.\n")
                vgs_error = 0
                if voltages[gate] == voltages[source]:
                    if gate == source:
                        warning_message += (f"For {mos_type} {name}, the gate node ({gate}) is connected to the source node ({source}).\n")
                        warning_message += (f"Suggestion: Please {mos_type} {name}, please divide its gate ({gate}) and source ({source}) connection.\n")
                    else:
                        vgs_error = 1
                        warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is equal to the source node ({source}) voltage.\n")
                elif voltages[gate] < voltages[source]:
                    vgs_error = 1
                    warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is lower than the source node ({source}) voltage.\n")
                elif voltages[gate] <= voltages[source] + vthn:
                    vgs_error = 1
                    warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is lower than the source node ({source}) voltage plus the threshold voltage.\n")
                if vgs_error == 1:
                    warning_message += (f"Suggestion: Please set {mos_type} {name} with an activated state by increasing the gate voltage or decreasing the source voltage and make sure V_GS > V_TH.\n")
            if mos_type == "PMOS":
                vds_error = 0
                if voltages[drain] == vdd_voltage:
                    if drain.lower() == "vdd":
                        warning_message += (f"Suggestion: Please avoid connect {mos_type} {name} drain to the vdd.\n")
                    else:
                        vds_error = 1
                        warning_message += (f"For {mos_type} {name}, the drain node ({drain}) voltage is V_dd.\n")
                elif voltages[drain] > voltages[source]:
                    vds_error = 1
                    warning_message += (f"For {mos_type} {name}, the drain node ({drain}) voltage is higher than the source node ({source}) voltage.\n")
                if vds_error == 1:
                    warning_message += (f"Suggestion: Please set {mos_type} {name} with an activated state and make sure V_DS < V_GS - V_TH.\n")
                vgs_error = 0
                if voltages[gate] == voltages[source]:
                    if gate == source:
                        warning_message += (f"For {mos_type} {name}, the gate node ({gate}) is connected to the source node ({source}).\n")
                        warning_message += f"Suggestion: Please {mos_type} {name}, please divide its gate ({gate}) and source ({source}) connection.\n"
                    else:
                        vgs_error = 1
                        warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is equal to the source node ({source}) voltage.\n")
                elif voltages[gate] > voltages[source]:
                    vgs_error = 1
                    warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is higher than the source node ({source}) voltage.\n")
                elif voltages[gate] >= voltages[source] - vthp:
                    vgs_error = 1
                    warning_message += (f"For {mos_type} {name}, the gate node ({gate}) voltage is higher than the source node ({source}) voltage plus the threshold voltage.\n")
                if vgs_error == 1:
                    warning_message += (f"Suggestion: Please set {mos_type} {name} with an activated state by decreasing the gate voltage or incresing the source voltage and make sure V_GS < V_TH.\n")

    if task_id in [1, 2, 3, 4, 5, 6, 8, 13]:
        if resistance_exist == 0:
            warning_message += "There is no resistance in the netlist.\n"
            warning_message += "Suggestion: Please add a resistance load in the netlist.\n"
            warning = 1
    if task_id == 9:
        if first_stage_out == None:
            warning_message += "There is no first stage output in the netlist.\n"
            warning_message += "Suggestion: Please add a first stage output in the netlist.\n"
            warning = 1
        elif (first_stage_out == miller_node_1 and miller_node_2 == "vout") or (first_stage_out == miller_node_2 and miller_node_1 == "vout"):
            pass
        elif miller_node_1 == None:
            warning_message += "There no Miller capacitor in the netlist.\n"
            warning_message += "Suggestion: Please correctly connect the Miller compensation capacitor."
            warning = 1
        else:
            warning_message += "The Miller compensation capacitor is not correctly connected.\n"
            warning_message += "Suggestion: Please correctly connect the Miller compensation capacitor."
            warning = 1
    if task_id == 10 and has_diodeload == 0:
        warning_message += "There is no diode-connected load in the netlist.\n"
        warning_message += "Suggestion: Please add a diode-connected load in the netlist.\n"
        warning = 1
    warning_message = warning_message.strip()
    if warning_message == "":
        warning = 0
    else:
        warning = 1
        warning_message = "According to the operating point check, there are some issues, which defy the general operating principles of MOSFET devices. \n" + warning_message + "\n"
        warning_message += "\nPlease help me fix the issues and rewrite the corrected complete code.\n"
    return warning, warning_message

    
def check_function(task_id, code_path, task_type):
    fwrite_code_path = "{}_check.py".format(code_path.rsplit(".", 1)[0])
    fwrite_code = open(fwrite_code_path, 'w')
    if task_type == "CurrentMirror":
        _cm_checker = "problem_check/CurrentMirror_fixed.py" if getattr(args, "use_fixed_checker", False) else "problem_check/CurrentMirror.py"
        test_code = open(_cm_checker, "r").read()
        code = open(code_path, 'r').read()
        code = code + "\n" + test_code
        fwrite_code.write(code)
        fwrite_code.close()
    elif task_type == "Amplifier" or task_type == "Opamp":
        voltage = "1.0"
        test_code = open(f"problem_check/{task_type}.py", "r").read()
        for line in open(code_path, 'r').readlines():
            if line.startswith("circuit.V") and "vin" in line.lower():
                
                parts = line.split("#")[0].strip().rstrip(")").split(",")
                raw_voltage = parts[-1].strip()
                if raw_voltage[0] == "\"" or raw_voltage[0] == "'":
                    raw_voltage = raw_voltage[1:-1]
                if "dc" in raw_voltage.lower():
                    voltage = raw_voltage.split(" ")[1]
                else:
                    voltage = raw_voltage
                new_voltage = " \"dc {} ac 1n\"".format(voltage)
                parts[-1] = new_voltage
                line = ",".join(parts) + ")\n"

            fwrite_code.write(line)
        fwrite_code.write("\n")
        fwrite_code.write(test_code)
        fwrite_code.close()
    elif task_type == "Inverter":
        test_code = open("problem_check/Inverter.py", "r").read()
        code = open(code_path, 'r').read()
        code = code + "\n" + test_code
        fwrite_code.write(code)
        fwrite_code.close()
    else:
        return 0, ""
    try:
        result = subprocess.run(["python", "-u", fwrite_code_path], check=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
        func_error = 0
        return_message = ""
    except subprocess.CalledProcessError as e:
        func_error = 1
        return_message = "\n".join(e.stdout.split("\n"))

    return func_error, return_message

import numpy as np
def get_best_voltage(dc_file_path, target_voltage=2.5):
    fopen = open(dc_file_path, 'r')
    vin = np.array([float(x) for x in fopen.readline().strip().split(" ")])
    vout = np.array([float(x) for x in fopen.readline().strip().split(" ")])
    if np.max(vout) - np.min(vout) < 1e-6:
        return 1, 0

    distances = np.abs(vout - target_voltage)
    min_distance = np.min(distances)
    min_indices = np.where(distances == min_distance)[0]
    best_index = min_indices[np.argmin(np.abs(vin[min_indices] - target_voltage))]
    
    return 0, vin[best_index]


def get_vin_name(netlist_content, task_type):
    vinn_name = "in"
    vinp_name = None
    for line in netlist_content.split("\n"):
        if not line.lower().startswith("v"):
            continue
        if len(line.lower().split()) < 2:
            continue
        if task_type == "Amplifier" and "vin" in line.lower().split()[1]:
            vinn_name = line.split()[0][1:]
        if task_type == "Opamp" and "vinp" in line.lower().split()[1]:
            vinp_name = line.split()[0][1:]
        if task_type == "Opamp" and "vinn" in line.lower().split()[1]:
            vinn_name = line.split()[0][1:]
    return vinn_name, vinp_name


def replace_voltage(raw_code, best_voltage, vinn_name, vinp_name):
    target_sources = []
    if vinn_name:
        target_sources.append(vinn_name.lower())
    if vinp_name:
        target_sources.append(vinp_name.lower())

    replacements = 0
    new_code_lines = []
    for line_num, line in enumerate(raw_code.split("\n"), 1):
        if "circuit.v(" in line.lower():
            try:
                start_idx = line.lower().find("circuit.v(")
                open_parens = 1
                close_idx = start_idx + len("circuit.v(")
                while open_parens > 0 and close_idx < len(line):
                    if line[close_idx] == '(':
                        open_parens += 1
                    elif line[close_idx] == ')':
                        open_parens -= 1
                    close_idx += 1
                if open_parens == 0:
                    v_def = line[start_idx:close_idx]
                    v_parts = v_def.split(',')
                    name_part = v_parts[0].split('(')[1].strip()
                    if (name_part.startswith("'") and name_part.endswith("'")) or \
                       (name_part.startswith('"') and name_part.endswith('"')):
                        name_part = name_part[1:-1]
                    if name_part.lower() in target_sources:
                        if len(v_parts) >= 3:
                            last_part = v_parts[-1].strip()
                            if '#' in last_part:
                                value_part, comment = last_part.split('#', 1)
                                new_last_part = f" {best_voltage} #{comment}"
                            else:
                                if ')' in last_part:
                                    new_last_part = f" {best_voltage})"
                                else:
                                    new_last_part = f" {best_voltage}"
                            v_parts[-1] = new_last_part
                            new_v_def = ','.join(v_parts)
                            line = line[:start_idx] + new_v_def + line[close_idx:]
                            replacements += 1
            except Exception as e:
                pass
        new_code_lines.append(line)
    return "\n".join(new_code_lines)

def connect_vinn_vinp(dc_sweep_code, vinn_name, vinp_name):
    new_code = ""
    for line in dc_sweep_code.split("\n"):
        if not line.lower().startswith("circuit.v"):
            new_code += line + "\n"
            continue
        if vinp_name is not None and (line.lower().startswith(f"circuit.v('{vinp_name.lower()}'") or line.lower().startswith(f"circuit.v(\"{vinp_name.lower()}\"")):
            new_line = "circuit.V('dc', 'Vinn', 'Vinp', 0.0)\n"
            new_code += new_line
        else:
            new_code += line + "\n"
    return new_code

def get_subcircuits_info(subcircuits, 
                    lib_data_path = "lib_info.tsv", task_data_path = "problem_set.tsv"):
    lib_df = pd.read_csv(lib_data_path, delimiter='\t')
    task_df = pd.read_csv(task_data_path, delimiter='\t')
    columns = ["Id", "Circuit Type", "Gain/Differential-mode gain (dB)", "Common-mode gain (dB)", "Input", "Output"]
    subcircuits_df = pd.DataFrame(columns=columns)
    for sub_id in subcircuits:
        sub_type = task_df.loc[task_df['Id'] == sub_id, 'Type'].item()
        sub_gain = float(lib_df.loc[lib_df['Id'] == sub_id, 'Av (dB)'].item())
        sub_com_gan = float(lib_df.loc[lib_df['Id'] == sub_id, 'Com Av (dB)'].item())
        sub_gain = "{:.2f}".format(sub_gain)
        sub_com_gan = "{:.2f}".format(sub_com_gan)
        sub_input = task_df.loc[task_df['Id'] == sub_id, 'Input'].item()
        input_node_list = sub_input.split(", ")
        input_node_list = [node for node in input_node_list if "bias" not in node]
        sub_input = ", ".join(input_node_list)

        sub_output = task_df.loc[task_df['Id'] == sub_id, 'Output'].item()
        output_node_list = sub_output.split(", ")
        output_node_list = [node for node in output_node_list if "outn" not in node and "outp" not in node]
        sub_output = ",".join(output_node_list)
        
        new_row = {'Id': sub_id, "Circuit Type": sub_type, "Gain/Differential-mode gain (dB)": sub_gain, "Common-mode gain (dB)": sub_com_gan, "Input": sub_input, "Output": sub_output}
        subcircuits_df = pd.concat([subcircuits_df, pd.DataFrame([new_row])], ignore_index=True)
    subcircuits_info = subcircuits_df.to_csv(sep='\t', index=False)
    return subcircuits_info


def get_note_info(subcircuits,
                    lib_data_path = "lib_info.tsv", task_data_path = "problem_set.tsv"):
    lib_df = pd.read_csv(lib_data_path, delimiter='\t')
    task_df = pd.read_csv(task_data_path, delimiter='\t')
    note_info = ""

    for sub_id in subcircuits:
        sub_type = task_df.loc[task_df['Id'] == sub_id, 'Type'].item()
        sub_name = task_df.loc[task_df['Id'] == sub_id, 'Submodule Name'].item()
        sub_bias_voltage = lib_df.loc[lib_df['Id'] == sub_id, 'Voltage Bias'].item()
        if "Amplifier" not in sub_type and "Opamp" not in sub_type:
            continue
        sub_phase = lib_df.loc[lib_df['Id'] == sub_id, 'Vin(n) Phase'].item()
        if sub_type == "Amplifier":
            if sub_phase == "inverting":
                other_sub_phase = "non-inverting"
            else:
                other_sub_phase = "inverting"
            note_info += f"The Vin of {sub_name} is the {sub_phase} input.\n"
            note_info += f"There is NO in {other_sub_phase} input in {sub_name}.\n"
            note_info += f"The DC operating voltage for Vin is {sub_bias_voltage} V.\n"
        elif sub_type == "Opamp":
            if sub_phase == "inverting":
                other_sub_phase = "non-inverting"
            else:
                other_sub_phase = "inverting"
            note_info += f"The Vinn of {sub_name} is the {sub_phase} input.\n"
            note_info += f"The Vinp of {sub_name} is the {other_sub_phase} input.\n"
            note_info += f"The DC operating voltage for Vinn/Vinp is {sub_bias_voltage} V.\n"
    return note_info, sub_bias_voltage


def get_call_info(subcircuits,
                    lib_data_path = "lib_info.tsv", task_data_path = "problem_set.tsv"):
    template = '''```python
from p[ID]_lib import *
# declare the subcircuit
circuit.subcircuit([SUBMODULE_NAME]())
# create a subcircuit instance
circuit.X('1', '[SUBMODULE_NAME]', [INPUT_OUTPUT])
```
'''
    lib_df = pd.read_csv(lib_data_path, delimiter='\t')
    task_df = pd.read_csv(task_data_path, delimiter='\t')
    call_info = ""
    for it, subcircuit in enumerate(subcircuits):
        sub_id = subcircuit
        sub_name = task_df.loc[task_df['Id'] == sub_id, 'Submodule Name'].item()
        input_nodes = task_df.loc[task_df['Id'] == sub_id, 'Input'].item()
        output_nodes = task_df.loc[task_df['Id'] == sub_id, 'Output'].item()
        sub_info = template.replace('[SUBMODULE_NAME]', sub_name)
        input_node_list = input_nodes.split(", ")
        input_node_list = [node for node in input_node_list if "bias" not in node]
        input_info = ", ".join([f"'{input_node}'" for input_node in input_node_list])
        output_node_list = output_nodes.split(", ")
        output_node_list = [node for node in output_node_list if "outn" not in node and "outp" not in node]
        output_info = ", ".join([f"'{output_node}'" for output_node in output_node_list])
        if input_info !=  "" and output_info != "":
            input_output = f"{input_info}, {output_info}"
        elif input_info == "":
            input_output = f"{output_info}"
        else:
            input_output = f"{input_info}"
        sub_info = sub_info.replace('[INPUT_OUTPUT]', input_output)
        sub_info = sub_info.replace('[ID]', str(sub_id))
        call_info += sub_info
    return call_info

global generator
generator = None


def write_pyspice_code(sp_code_path, code_path, op_path):
    sp_code = open(sp_code_path, 'r')
    code = open(code_path, 'w')
    import_template = """import math
from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
"""
    code.write(import_template)
    subcircuits_used = set()
    sp_code.seek(0)
    for line in sp_code.readlines():
        line = line.strip()
        if line.startswith('X'):
            parts = line.split()
            if len(parts) >= 3:
                subckt_name = parts[-1]
                subcircuits_used.add(subckt_name)
    for subckt in subcircuits_used:
        code.write(f"from {subckt.lower()} import *\n")
    
    code.write("\n# Create the circuit\n")
    code.write("circuit = Circuit('circuit')\n\n")
    sp_code.seek(0)
    for line in sp_code.readlines():
        line = line.strip()
        if not line or line.startswith('*'):
            continue
        if line.startswith('.subckt') or line.startswith('.ends'):
            continue
        if line.startswith(".model"):
            parts = line.split()
            if len(parts) >= 3:
                model_name = parts[1]
                model_type = parts[2]
                params_str = ' '.join(parts[3:])
                param_dict = parse_model_params(params_str)
                param_args = ', '.join([f"{k}='{v}'" for k, v in param_dict.items()])
                code.write(f"circuit.model('{model_name}', '{model_type}', {param_args})\n")
        elif line.startswith('X'):
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0][1:]  # 去掉'X'
                subckt_name = parts[-1]
                nodes = parts[1:-1]
                code.write(f"circuit.subcircuit({subckt_name}())\n")
                nodes_str = ', '.join([f"'{node}'" for node in nodes])
                code.write(f"circuit.X('{name}', '{subckt_name}', {nodes_str})\n")
        elif line[0].upper() in ['R', 'C', 'L', 'V', 'I']:
            element_type = line[0].upper()
            parts = line.split()
            if len(parts) >= 4:
                name = parts[0][1:]
                n1 = parts[1]
                n2 = parts[2]
                if n1 == '0' or n1.lower() == 'gnd':
                    n1 = 'circuit.gnd'
                else:
                    n1 = f"'{n1}'"
                    
                if n2 == '0' or n2.lower() == 'gnd':
                    n2 = 'circuit.gnd'
                else:
                    n2 = f"'{n2}'"
                if element_type in ['V', 'I'] and parts[3].upper() == 'DC' and len(parts) >= 5:
                    value = f"'{parts[4]}'"
                else:
                    value = f"'{parts[3]}'"
                
                code.write(f"circuit.{element_type}('{name}', {n1}, {n2}, {value})\n")
        elif line.startswith('M'):
            parts = line.split()
            if len(parts) >= 6:
                name = parts[0][1:]
                drain = f"'{parts[1]}'"
                gate = f"'{parts[2]}'"
                source = f"'{parts[3]}'"
                bulk = f"'{parts[4]}'"
                model = parts[5]
                params = {}
                for part in parts[6:]:
                    if '=' in part:
                        key, val = part.split('=')
                        if key.upper() in ['W', 'L']:
                            params[key.lower()] = f"'{val}'"
                
                param_str = ', '.join([f"{k}={v}" for k, v in params.items()])
                if param_str:
                    code.write(f"circuit.MOSFET('{name}', {drain}, {gate}, {source}, {bulk}, model='{model}', {param_str})\n")
                else:
                    code.write(f"circuit.MOSFET('{name}', {drain}, {gate}, {source}, {bulk}, model='{model}')\n")
        elif line.startswith('.'):
            code.write(f"# {line}\n")
    
    code.write("\n# Simulator\n")
    code.write("simulator = circuit.simulator()\n")
    code.write(pyspice_template.replace("[OP_PATH]", op_path))
    code.close()
    sp_code.close()

def parse_model_params(params_str):
    import re
    param_dict = {}
    params_str = params_str.strip('()')
    param_pattern = r'(\w+)\s*=\s*([^\s]+)'
    matches = re.findall(param_pattern, params_str)
    
    for key, value in matches:
        param_dict[key] = value
    
    return param_dict


def optimize_code(code_path, task_id, task_type, task):
    code = ""
    with open(code_path, 'r') as f:
        lines = f.readlines()
        start_marker = "circuit = Circuit"
        end_marker = "simulator = circuit"
        
        recording = False
        for line in lines:
            if start_marker in line:
                recording = True
                code += line
            elif end_marker in line:
                recording = False
                break
            elif recording:
                code += line
    optimize_prompt = optimize_template.replace("[CODE]", code)
    while True:
        try:
            prompt_path = code_path.replace("_success.py", "_optimize_prompt.md")
            with open(prompt_path, 'w') as f:
                f.write(optimize_prompt)
            completion = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are an analog integrated circuits expert."},
                    {"role": "user", "content": optimize_prompt}
                ],
                temperature=args.temperature)
            if completion is None or type(completion)== str or completion.choices[0].message.content is None:
                time.sleep(30)
            else:
                result = completion.choices[0].message.content
                answer_path = code_path.replace("_success.py", "_optimize_answer.md")
                with open(answer_path, 'w') as f:
                    f.write(result)
                empty_code_error, answer_code = extract_code(result)
                if empty_code_error == 0:
                    break
        except Exception as e:
            print(e)
            print("sleep 30s")
            time.sleep(30)
    answer_code_path = code_path.replace("_success.py", "_optimize.py")
    answer_code_name = answer_code_path.split("/")[-1]
    with open(answer_code_path, 'w') as f:
        f.write(answer_code)
    
    base_path = os.path.dirname(code_path)
    shutil.copy("optimize/circuit_optimizer_helper.py", base_path)
    if "voltage gain" in task.lower():
        target = "gain"
    elif "gbw" in task.lower():
        if "gbw/power" in task.lower():
            target = "fom"
        else:
            target = "gbw"
    else:
        target = "fom"
        
    os.system(f"cd {base_path} && python circuit_optimizer_helper.py {answer_code_name} {target}")

    

def work(task, input, output, task_id, it, background, task_type, flog = None, 
            money_quota = 100, subcircuits = None, normal_vout = None, testbench = None,
            optimize = False):

    global generator

    # --- L0 极简脚手架对照臂（实验，flag 门控 + 惰性 import；关时 baseline 零影响，删文件也不影响）---
    if args.minimal_scaffold and task_type in complex_task_type:
        from experiments import exp_minimal_scaffold
        return exp_minimal_scaffold.minimal_work(
            task=task, input=input, output=output, task_id=task_id, it=it,
            task_type=task_type, normal_vout=normal_vout, testbench=testbench,
            client=client, args=args, run_code=run_code, extract_code=extract_code,
            encode_image=encode_image)

    total_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    if task_type in complex_task_type:
        bias_voltage = 2.5

    if task_type not in complex_task_type or args.no_tool:
        if args.ngspice:
            fopen = open('prompt_template_ngspice.md','r')
        else:
            fopen = open('prompt_template.md','r')
        
        if args.no_prompt:
            fopen = open('prompt_template_wo_prompt.md', 'r')
        elif args.no_context:
            fopen = open('prompt_template_wo_context.md', 'r')
        elif args.no_chain:
            fopen = open('prompt_template_wo_chain_of_thought.md', 'r')
        elif args.no_tool and task_type in complex_task_type:
            fopen = open('prompt_template_wo_tool.md', 'r')
        
        
        if optimize:
            fopen = open("prompt_template_optimize.md", 'r')
        
        prompt = fopen.read()

        prompt = prompt.replace('[TASK]', task)
        prompt = prompt.replace('[INPUT]', input)
        prompt = prompt.replace('[OUTPUT]', output)
        

    else:
        if task_type not in ["Mixer", "BandPass", "BandStop", "LowPass", "HighPass"]:
            file_name = "prompt_template_complex"
        else:
            file_name = "prompt_template"
        if args.no_context:
            file_name += "_wo_context"
        
        if args.ngspice:
            file_name += "_ngspice"

        if args.no_chain:
            file_name += "_wo_chain_of_thought"
        
        fopen = open(f"{file_name}.md", "r")
        prompt = fopen.read()

        prompt = prompt.replace('[TASK]', task)
        prompt = prompt.replace('[INPUT]', input)
        prompt = prompt.replace('[OUTPUT]', output)
        if task_type == "Oscillator":
            prompt += bias_usage

    # --- exp6 假设模型钩子①：生成前加 DESIGN HYPOTHESIS（仅 basic 任务，flag 门控 + 惰性 import）---
    if args.exp6 and task_type not in complex_task_type:
        from experiments import exp6
        prompt += exp6.hypothesis_block()

    prompt_vlm_template = open("vlm_debug_prompt.md", 'r').read()

    if background is not None:
        prompt += "\n\nHint Background: \n" + background + "\n## Answer \n"

    fopen.close()

    fopen_exe_error = open('execution_error.md', 'r')
    prompt_exe_error = fopen_exe_error.read()
    fopen_exe_error.close()

    fopen_sim_error = open('simulation_error.md', 'r')
    prompt_sim_error = fopen_sim_error.read()
    fopen_sim_error.close()

    messages = [
            {"role": "system", "content": "You are an analog integrated circuits expert."},
            {"role": "user", "content": prompt}
            ]
    if "o1" in args.model:
        messages.pop(0)
    elif "deepseek" in args.model:
        messages.pop(0)
        messages[0]["content"] = "You are an analog integrated circuits expert." + messages[0]["content"]
    
    completion = None
    if args.seed_round0_answer:
        # exp10 同起点对照:round0 用固定的失败候选,跳过 LLM 初次生成(不计 token)
        answer = open(args.seed_round0_answer).read()
    else:
        retry = True
        while retry:
            try:
                print("start {} completion".format(args.model))
                completion = client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature
                )
                if completion is None or type(completion) == str or completion.choices[0].message.content is None:
                    time.sleep(30)
                else:
                    break
            except openai.APIStatusError as e:
                print("Encountered an APIStatusError. Details:")
                print(e)
                time.sleep(30)

        if "gpt" in args.model or "gemini" in args.model or "deepseek" in args.model or "qwen" in args.model.lower() or "claude" in args.model.lower() or "o1" in args.model:
            answer = completion.choices[0].message.content
        else:
            answer = completion['message']['content']
    
    if hasattr(completion, 'usage'):
        total_tokens += completion.usage.total_tokens
        total_prompt_tokens += completion.usage.prompt_tokens
        total_completion_tokens += completion.usage.completion_tokens
        print(f"\n=== Token Usage (Initial Request) ===")
        print(f"Prompt tokens: {completion.usage.prompt_tokens}")
        print(f"Completion tokens: {completion.usage.completion_tokens}")
        print(f"Total tokens: {completion.usage.total_tokens}")
        print(f"Cumulative total: {total_tokens}")
        print(f"===================================\n")

    if "gpt-3" in args.model:
        model_dir = 'gpt3p5'
    elif "deepseek-chat" in args.model:
        model_dir = "deepseek-v3"
    else:
        model_dir = str(args.model).replace(":", "-").replace("/", "-")
    
    if args.ngspice:
        model_dir += '_ngspice'
    
    if args.no_prompt:
        model_dir += "_no_prompt"
    elif args.no_context:
        model_dir += "_no_context"
    elif args.no_chain:
        model_dir += "_no_chain"
    
    if args.no_vlm:
        model_dir += "_no_vlm"
    
    if args.num_of_retry > 3:
        model_dir += "_retry_{}".format(args.num_of_retry)
    
    if args.no_tool:
        model_dir += "_no_tool"

    if args.exp3_routing:
        model_dir += "_exp3"

    if args.exp4_cot:
        model_dir += "_exp4cot"

    if args.exp4_op_cot:
        model_dir += "_exp4op"

    if args.exp6:
        model_dir += "_exp6" + ("_nodki" if args.exp6_no_dki else "")
    if args.exp6_fb_only:
        model_dir += "_exp6_fbonly"
    if args.run_tag:
        model_dir += args.run_tag
    if args.output_suffix:
        model_dir += f"_{args.output_suffix}"

    if not os.path.exists(model_dir):
        try:
            os.mkdir(model_dir)
        except:
            pass
    if not os.path.exists('{}/p{}'.format(model_dir, task_id)):
        try:
            os.mkdir('{}/p{}'.format(model_dir, task_id))
        except:
            pass

    empty_code_error, raw_code = extract_code(answer)
    operating_point_path = "{}/p{}/{}/p{}_{}_{}_op.txt".format(model_dir, task_id, it, task_id, it, 0)
    if not args.ngspice and "simulator = circuit.simulator()" not in raw_code:
        raw_code += "\nsimulator = circuit.simulator()\n"
    if args.ngspice and ".end" in raw_code:
        raw_code = raw_code.replace(".end", "")

    code_id = 0
    if not args.ngspice:
        if task_type != "Oscillator" and task_type != "Mixer":
            code = raw_code + pyspice_template.replace("[OP_PATH]", operating_point_path)
        else:
            code = raw_code
    else:
        code = raw_code

    fwrite_input = open('{}/p{}/p{}_{}_input.txt'.format(model_dir, task_id, task_id, it), 'w')
    fwrite_input.write(prompt)
    fwrite_input.flush()
    fwrite_output = open('{}/p{}/p{}_{}_output.txt'.format(model_dir, task_id, task_id, it), 'w')
    fwrite_output.write(answer)
    fwrite_output.flush()
    
    existing_code_files = os.listdir("{}/p{}".format(model_dir, task_id))
    for existing_code_file in existing_code_files:
        if existing_code_file.endswith(".sp"):
            os.remove("{}/p{}/{}".format(model_dir, task_id, existing_code_file))
        if existing_code_file.endswith("_op.txt"):
            os.remove("{}/p{}/{}".format(model_dir, task_id, existing_code_file))

    if os.path.exists("{}/p{}/{}".format(model_dir, task_id, it)):
        existing_code_files = os.listdir("{}/p{}/{}".format(model_dir, task_id, it))
        for existing_code_file in existing_code_files:
            if os.path.isfile("{}/p{}/{}/{}".format(model_dir, task_id, it, existing_code_file)):
                try:
                    os.remove("{}/p{}/{}/{}".format(model_dir, task_id, it, existing_code_file))
                except:
                    pass

    while code_id < args.num_of_retry:
        messages.append({"role": "assistant", "content": answer})

        if not os.path.exists("{}/p{}/{}".format(model_dir, task_id, it)):
            os.mkdir("{}/p{}/{}".format(model_dir, task_id, it))

        code_path = '{}/p{}/{}/p{}_{}_{}.py'.format(model_dir, task_id, it, task_id, it, code_id)
        if args.ngspice:
            code_path = code_path.replace(".py", ".sp")
        fwrite_code = open(code_path, 'w')
        fwrite_code.write(code)
        fwrite_code.close()

        if args.ngspice:
            sp_code_path = code_path
            code_path = code_path.replace(".sp", ".py")
            write_pyspice_code(sp_code_path, code_path, operating_point_path)
            answer_code = open(code_path, 'r').read()
            code = answer_code
        else:
            answer_code = code
        
        if optimize:
            shutil.copy("mosfet_model/model.py", "/".join(code_path.split("/")[:-1]))
        
        if task_type in complex_task_type and not args.no_tool:
            shutil.copy("opamp.py", "/".join(code_path.split("/")[:-1]))
        
        execution_error, simulation_error, execution_error_info, floating_node = run_code(code_path)

        dc_sweep_error = 0
        dc_sweep_success = 0
        route_decision = None
        _cx_fresh_raw_prompt = None
        _cx_prior_b_route = False
        warning = 0
        func_error = 0
        func_error_message = ""

        if execution_error == 0 and simulation_error == 0:
            if task_type not in complex_task_type:
                # basic task
                _, code_netlist = None, answer_code
                code_netlist += output_netlist_template
                code_netlist_path = "{}/p{}/{}/p{}_{}_{}_netlist_gen.py".format(model_dir, task_id, it, task_id, it, code_id)
                fwrite_code_netlist = open(code_netlist_path, 'w')
                fwrite_code_netlist.write(code_netlist)
                fwrite_code_netlist.close()
                
                netlist_path = "{}/p{}/{}/p{}_{}_{}_netlist.sp".format(model_dir, task_id, it, task_id, it, code_id)
                result = subprocess.run(["python", "-u", code_netlist_path], check=True, text=True, 
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
                netlist_file_path = "{}/p{}/{}/p{}_{}_{}_netlist.sp".format(model_dir, task_id, it, task_id, it, code_id)
                fwrite_netlist = open(netlist_file_path, 'w')
                fwrite_netlist.write("\n".join(result.stdout.split("\n")[1:]))
                fwrite_netlist.close()

                ## special for Opamp: dc sweep
                
                if "Opamp" in task_type or "Amplifier" in task_type:
                    vinn_name = "in"
                    vinp_name = "inp"
                    netlist_content = open(netlist_file_path, 'r').read()
                    vinn_name, vinp_name = get_vin_name(netlist_content, task_type)
                    dc_sweep_code_path = '{}/p{}/{}/p{}_{}_{}_dc_sweep.py'.format(model_dir, task_id, it, task_id, it, code_id)
                    dc_file_path = '{}/p{}/{}/p{}_{}_{}_dc.txt'.format(model_dir, task_id, it, task_id, it, code_id)
                    _, dc_sweep_code = None, answer_code
                    if "simulator = circuit.simulator()" not in dc_sweep_code:
                        dc_sweep_code += "\nsimulator = circuit.simulator()\n"
                    if task_type == "Opamp":
                        dc_sweep_code = connect_vinn_vinp(dc_sweep_code, vinn_name, vinp_name)
                    dc_sweep_code += dc_sweep_template.replace("[IN_NAME]", vinn_name).replace("[DC_PATH]", dc_file_path)
                    fwrite_dc_sweep_code = open(dc_sweep_code_path, 'w')
                    fwrite_dc_sweep_code.write(dc_sweep_code)
                    fwrite_dc_sweep_code.close()
                    try:
                        subprocess.run(["python", "-u", dc_sweep_code_path], check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
                        target_voltage = 2.5 if not optimize else 0.6
                        dc_sweep_error, best_voltage = get_best_voltage(dc_file_path, target_voltage)
                        file_name = "{}/p{}/{}/p{}_{}_{}_best_voltage.txt".format(model_dir, task_id, it, task_id, it, code_id)
                        with open(file_name, 'w') as f:
                            f.write(str(best_voltage))
                        assert dc_sweep_error == 0
                        os.rename(code_path, code_path + ".bak")
                        _, raw_code = None, answer_code
                        if "simulator = circuit.simulator()" not in raw_code:
                            raw_code += "\nsimulator = circuit.simulator()\n"
                        new_code = replace_voltage(raw_code, best_voltage, vinn_name, vinp_name)
                        # write new op analysis code
                        with open(f"{code_path}", "w") as f:
                            f.write(new_code)
                        execution_error_1, simulation_error_1, execution_error_info_1, floating_node_1 = run_code(code_path)
                        assert execution_error_1 == 0
                        assert simulation_error_1 == 0
                        # All dc sweep passed
                        # generate a new netlist with the best voltage, replace _gen.py and .sp
                        new_code_netlist = new_code + output_netlist_template
                        code_netlist_path = "{}/p{}/{}/p{}_{}_{}_netlist_gen.py".format(model_dir, task_id, it, task_id, it, code_id)
                        fwrite_code_netlist = open(code_netlist_path, 'w')
                        fwrite_code_netlist.write(new_code_netlist)
                        fwrite_code_netlist.close()
                        netlist_path = "{}/p{}/{}/p{}_{}_{}_netlist.sp".format(model_dir, task_id, it, task_id, it, code_id)
                        result = subprocess.run(["python", "-u", code_netlist_path], check=True, text=True, 
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
                        netlist_file_path = "{}/p{}/{}/p{}_{}_{}_netlist.sp".format(model_dir, task_id, it, task_id, it, code_id)
                        fwrite_netlist = open(netlist_file_path, 'w')
                        fwrite_netlist.write("\n".join(result.stdout.split("\n")[1:]))
                        fwrite_netlist.close()
                        dc_sweep_success = 1
                    except:
                        if os.path.exists(code_path + ".bak"):
                            shutil.copy(code_path + ".bak", code_path)

                warning, warning_message = check_netlist(netlist_path, operating_point_path, input, output, task_id, task_type, optimize)
                func_error = 0
                # function-first(公平对照): op-point warning 不得挡住真正过 function checker 的电路。
                if warning == 0 or args.function_first:
                    func_error, func_error_message = check_function(task_id, code_path, task_type)
                    func_error_message = func_error_message.replace("Unsupported Ngspice version 38", "")
                    func_error_message = func_error_message.replace("Unsupported Ngspice version 36", "")
                    if func_error ==0:
                        os.rename(code_path, code_path.rsplit(".", 1)[0] + "_success.py")
                        token_info_path = f'{model_dir}/p{task_id}/{it}/token_info_retry{code_id}.txt'
                        with open(token_info_path, 'w') as ftmp_write:
                            ftmp_write.write(f"Retry: {code_id}\n")
                            ftmp_write.write(f"Total tokens: {total_tokens}\n")
                            ftmp_write.write(f"Total prompt tokens: {total_prompt_tokens}\n")
                            ftmp_write.write(f"Total completion tokens: {total_completion_tokens}\n")
                            ftmp_write.write(f"Status: Success\n")
                        
                        optimize_code_path = code_path.rsplit(".", 1)[0] + "_success.py"
                        if optimize:
                            optimize_code(optimize_code_path, task_id, task_type, task)
                        break

                if args.exp10_route and (warning == 1 or func_error == 1):
                    # exp10 route hook: diagnose whether the failed topology is parameter-fixable (A),
                    # biasable-but-still-functionally-wrong (A_proxy_only), or structurally unsalvageable (B).
                    try:
                        from experiments import exp10_route
                        route_decision = exp10_route.classify_failure(netlist_path)
                        route_marker_path = "{}/p{}/{}/exp10_route_{}".format(model_dir, task_id, it, code_id)
                        exp10_route.write_route_marker(route_marker_path, route_decision)
                        if route_decision.label in ("A", "already_correct") and route_decision.sol is not None:
                            # A = 求解器找到过 oracle 的参数;already_correct = Tier-0 发现
                            # 原始参数本来就过 oracle(warning 门假杀) → 原样放行。
                            solved_code_path = code_path.rsplit(".", 1)[0] + "_success.py"
                            solved_netlist_path = code_path.rsplit(".", 1)[0] + "_exp10_pathA.sp"
                            exp10_route.write_path_a_success(netlist_path, route_decision.sol, solved_code_path, solved_netlist_path)
                            token_info_path = f'{model_dir}/p{task_id}/{it}/token_info_retry{code_id}.txt'
                            _tag = "A" if route_decision.label == "A" else "A0"
                            with open(token_info_path, 'w') as ftmp_write:
                                ftmp_write.write(f"Retry: {code_id}\n")
                                ftmp_write.write(f"Total tokens: {total_tokens}\n")
                                ftmp_write.write(f"Total prompt tokens: {total_prompt_tokens}\n")
                                ftmp_write.write(f"Total completion tokens: {total_completion_tokens}\n")
                                ftmp_write.write(f"Status: Success(exp10_route_{_tag})\n")
                            break
                    except Exception as e:
                        if os.getenv("EXP10_REQUIRE_FROZEN_PROBES") == "1":
                            raise RuntimeError(
                                "strict Basic full-flow routing failed; refusing "
                                "to continue without the registered frozen probe"
                            ) from e
                        route_decision = None
            else:
                # complex task
                pyspice_template_complex = open(f"problem_check/{task_type}.py", "r").read()
                figure_path = "{}/p{}/{}/p{}_{}_{}_figure".format(model_dir, task_id, it, task_id, it, code_id)

                if not args.ngspice:
                    code = raw_code + pyspice_template_complex.replace("[FIGURE_PATH]", figure_path).replace('[BIAS_VOLTAGE]', str(bias_voltage))
                else:
                    # code extract before line 'simulator = circuit.simulator()'
                    code = code.split("simulator = circuit.simulator()")[0] + "simulator = circuit.simulator()\n" + pyspice_template_complex.replace("[FIGURE_PATH]", figure_path).replace('[BIAS_VOLTAGE]', str(bias_voltage))
                
                if "import math" not in code:
                    code = "import math\n" + code
                shutil.copy(code_path, code_path.rsplit(".", 1)[0] + "_op.py")
                print("copy file {} to {}".format(code_path, code_path.rsplit(".", 1)[0] + "_op.py"))
                with open(f"{code_path}", "w") as f:
                    f.write(code)
                execution_error, simulation_error, execution_error_info, floating_node = run_code(code_path)
                if execution_error == 0 and simulation_error == 0:
                    os.rename(code_path, code_path.rsplit(".", 1)[0]+"_success.py")
                    token_info_path = f'{model_dir}/p{task_id}/{it}/token_info_retry{code_id}.txt'
                    with open(token_info_path, 'w') as ftmp_write:
                        ftmp_write.write(f"Retry: {code_id}\n")
                        ftmp_write.write(f"Total tokens: {total_tokens}\n")
                        ftmp_write.write(f"Total prompt tokens: {total_prompt_tokens}\n")
                        ftmp_write.write(f"Total completion tokens: {total_completion_tokens}\n")
                        ftmp_write.write(f"Status: Success\n")

                    break

                # exp10 complex routing (2026-07-11): 与 basic 同一机制——求解器在功能裕度上
                # 搜值(Path-A,oracle 复核后直接落地),搜不到给裕度测量+redirect(B)。
                route_decision_cx = None
                _inst_dir = "{}/p{}/{}".format(model_dir, task_id, it)
                _cx_prior_b_route = False
                if args.cx_raw_transient_payload and os.path.isdir(_inst_dir):
                    for _cx_marker_name in os.listdir(_inst_dir):
                        if not _cx_marker_name.startswith("exp10_routec_"):
                            continue
                        try:
                            with open(
                                    os.path.join(_inst_dir, _cx_marker_name),
                                    encoding="utf-8",
                            ) as _cx_marker_handle:
                                if _cx_marker_handle.readline().strip() == "label=B":
                                    _cx_prior_b_route = True
                                    break
                        except OSError:
                            continue
                if args.exp10_route and (execution_error == 1 or simulation_error == 1):
                    try:
                        from experiments import exp10_route_complex
                        # 成本控制(EXP10_CX_ROUTE_ONCE): 每实例只跑一次 DE 路由;
                        # 路由消息已在对话历史中,后续 retry 仍可见。
                        if os.getenv("EXP10_CX_ROUTE_ONCE") and any(
                                fn.startswith("exp10_routec_") for fn in os.listdir(_inst_dir)):
                            raise RuntimeError("_cx_route_once_skip")
                        _cx_marker_path = os.path.join(
                            _inst_dir, "exp10_routec_{}".format(code_id)
                        )
                        route_decision_cx = exp10_route_complex.route_complex(
                            task_type,
                            code_path,
                            _inst_dir,
                            route_id=code_id,
                            payload_mode=(
                                "raw_trace"
                                if args.cx_raw_transient_payload
                                else "facts"
                            ),
                        )
                        exp10_route_complex.write_marker(
                            _cx_marker_path, route_decision_cx
                        )
                        if route_decision_cx.label == "A" and route_decision_cx.solved_code:
                            solved_path = code_path.rsplit(".", 1)[0] + "_success.py"
                            with open(solved_path, "w", encoding="utf-8") as f:
                                f.write(route_decision_cx.solved_code)
                            token_info_path = f'{model_dir}/p{task_id}/{it}/token_info_retry{code_id}.txt'
                            with open(token_info_path, 'w') as ftmp_write:
                                ftmp_write.write(f"Retry: {code_id}\n")
                                ftmp_write.write(f"Total tokens: {total_tokens}\n")
                                ftmp_write.write(f"Total prompt tokens: {total_prompt_tokens}\n")
                                ftmp_write.write(f"Total completion tokens: {total_completion_tokens}\n")
                                ftmp_write.write("Status: Success(exp10_route_A)\n")
                            break
                    except Exception as _cx_route_exc:
                        if str(_cx_route_exc) != "_cx_route_once_skip":
                            try:
                                _cx_error = exp10_route_complex.ComplexRouteDecision(
                                    "ERROR",
                                    None,
                                    None,
                                    "router_exception={}: {}".format(
                                        type(_cx_route_exc).__name__, _cx_route_exc
                                    ),
                                )
                                exp10_route_complex.write_marker(
                                    os.path.join(
                                        _inst_dir,
                                        "exp10_routec_{}".format(code_id),
                                    ),
                                    _cx_error,
                                )
                            except Exception:
                                pass
                        route_decision_cx = None

                # Keep the exact search route-once, but remeasure each later
                # failed candidate in the raw arm. Attempt labels let the model
                # distinguish the accumulated trace trajectory.
                if (
                        args.cx_raw_transient_payload
                        and code_id < args.num_of_retry - 1
                        and (execution_error == 1 or simulation_error == 1)
                        and _cx_prior_b_route
                        and route_decision_cx is None
                ):
                    try:
                        from experiments import exp10_raw_transient
                        (
                            _cx_fresh_raw_prompt,
                            _cx_fresh_raw_trace,
                        ) = exp10_raw_transient.capture_candidate_raw_transient(
                            task_type,
                            code_path,
                            _inst_dir,
                            retry_id=code_id,
                        )
                        with open(
                                os.path.join(
                                    _inst_dir,
                                    "cx_raw_transient_refresh_{}".format(code_id),
                                ),
                                "w",
                                encoding="utf-8",
                        ) as _cx_refresh_marker:
                            _cx_refresh_marker.write(
                                "artifact_path={}\nhistory_policy={}\n".format(
                                    _cx_fresh_raw_trace["artifact_path"],
                                    _cx_fresh_raw_trace["history_policy"],
                                )
                            )
                    except Exception as _cx_raw_exc:
                        with open(
                                os.path.join(
                                    _inst_dir,
                                    "cx_raw_transient_refresh_error_{}".format(
                                        code_id
                                    ),
                                ),
                                "w",
                                encoding="utf-8",
                        ) as _cx_refresh_error_marker:
                            _cx_refresh_error_marker.write(
                                "{}: {}\n".format(
                                    type(_cx_raw_exc).__name__, _cx_raw_exc
                                )
                            )
        
        # Ignore the compatible error
        execution_error_info = execution_error_info.replace("Unsupported Ngspice version 38", "")
        execution_error_info = execution_error_info.replace("Unsupported Ngspice version 36", "")

        if dc_sweep_error == 1:
            new_prompt = "According to dc sweep analysis, changing the input voltage does not change the output voltage. Please check the netlist and rewrite the complete code.\n"
            new_prompt += "Reference operating point:\n"
            op_content = open(operating_point_path, 'r').read()
            new_prompt += op_content

            ftmp = open("{}/p{}/{}/dc_sweep_error_{}".format(model_dir, task_id, it, code_id), "w")
            ftmp.close()
        else:
            if dc_sweep_success == 1:
                new_prompt = f"According to dc sweep analysis, the best input voltage is {best_voltage}. Please use this voltage.\n"
            else:
                new_prompt = ""
            if empty_code_error == 1:
                new_prompt += "There is no complete code in your reply. Please generate a complete code."
                ftmp = open("{}/p{}/{}/empty_error_{}".format(model_dir, task_id, it, code_id), "w")
                ftmp.close()
            elif simulation_error == 1:
                new_prompt += prompt_sim_error.replace("[NODE]", floating_node)
                ftmp = open("{}/p{}/{}/simulation_error_{}".format(model_dir, task_id, it, code_id), "w")
                ftmp.close()
            elif execution_error == 1:
                if (
                        args.cx_raw_transient_payload
                        and (
                            _cx_prior_b_route
                            or (
                                locals().get("route_decision_cx") is not None
                                and getattr(
                                    locals().get("route_decision_cx"),
                                    "label",
                                    None,
                                ) == "B"
                            )
                        )):
                    # Keep the raw-trace arm free of checker-derived amplitude,
                    # peak, crossing, hysteresis, and threshold text that may
                    # otherwise leak through checker stdout/stderr on any retry.
                    execution_error_info = (
                        "The checker reported a functional failure. "
                        "Checker-derived scalar diagnostics are intentionally "
                        "withheld in this arm; use the attempt-labeled raw "
                        "transient traces provided in the conversation."
                    )
                figure_path = "{}/p{}/{}/p{}_{}_{}_figure.png".format(model_dir, task_id, it, task_id, it, code_id)
                # --- exp3 错误分流钩子（step2：仅分类+记录，不改 baseline 行为；step3 再接修复逻辑）---
                if args.exp3_routing:
                    from experiments import exp3_error_routing
                    exp3_error_routing.on_execution_error(
                        it_dir="{}/p{}/{}".format(model_dir, task_id, it),
                        code_id=code_id,
                        figure_path=figure_path,
                        execution_error_info=execution_error_info,
                    )
                # A route-once structured run has a fresh deterministic payload only on
                # the routed retry.  Its facts and diagnosis remain in message history;
                # do not require a second payload on later retries after the router is
                # intentionally skipped by EXP10_CX_ROUTE_ONCE.
                _structured_route_ready = True
                if args.cx_structured_fusion and code_id > 0:
                    _structured_route = locals().get('route_decision_cx')
                    _structured_route_ready = (
                        _structured_route is not None and
                        getattr(_structured_route, 'label', None) == 'B' and
                        bool(getattr(_structured_route, 'prompt', None))
                    )
                if (os.path.exists(figure_path) and client_vlm is not None and
                        code_id < args.num_of_retry - 1 and _structured_route_ready):
                    
                    if args.cx_structured_fusion:
                        # Keep raw checker-aligned facts in the main retry payload, and
                        # additionally force the waveform VLM to ground a structural edit in
                        # those same facts plus the candidate code.
                        _fusion_route = locals().get("route_decision_cx")
                        if (_fusion_route is None or
                                getattr(_fusion_route, "label", None) != "B" or
                                not getattr(_fusion_route, "prompt", None)):
                            raise RuntimeError("structured fusion requires a Complex Path-B route payload")
                        from experiments import exp10_structured_fusion
                        prompt_vlm = exp10_structured_fusion.build_prompt(
                            task, normal_vout, testbench, raw_code, _fusion_route.prompt)
                    elif args.exp4_cot:
                        # exp4: 代码可见 + CoT 诊断（喂候选电路 raw_code，解禁推理）；同模型同位置，仅换 prompt
                        from experiments import exp4_cot
                        prompt_vlm = exp4_cot.build_prompt(task, normal_vout, testbench, raw_code)
                    else:
                        prompt_vlm = prompt_vlm_template
                        prompt_vlm = prompt_vlm.replace("[TASK]", task)
                        prompt_vlm = prompt_vlm.replace("[NORMAL_VOUT]", normal_vout)
                        prompt_vlm = prompt_vlm.replace("[TESTBENCH]", testbench)
                    prompt_vlm_path = "{}/p{}/{}/p{}_{}_{}_prompt_vlm.md".format(model_dir, task_id, it, task_id, it, code_id)
                    with open(prompt_vlm_path, "w") as f:
                        f.write(prompt_vlm)
                    base64_image = encode_image(figure_path)
                    messages_vlm = [
                        {"role": "system", "content": "You are an analog integrated circuits expert."},
                        {"role": "user", "content": 
                            [   {"type": "text", "text": prompt_vlm},
                                {"type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}",
                                        "detail": "auto"
                                    }
                                }
                            ]
                        }
                    ]
                    vlm_retry = 3
                    answer_vlm = None
                    while vlm_retry > 0:
                        try:
                            completion_vlm = client_vlm.chat.completions.create(
                                model = vlm_model,
                                messages = messages_vlm,
                                temperature = 0.0,
                            )
                            if (completion_vlm is not None and
                                not isinstance(completion_vlm, str) and
                                hasattr(completion_vlm, 'choices') and
                                completion_vlm.choices and
                                completion_vlm.choices[0].message.content is not None):
                                answer_vlm = completion_vlm.choices[0].message.content
                                break
                        except openai.APIStatusError as e:
                            print("VLM APIStatusError:", e)
                        vlm_retry -= 1
                        if vlm_retry > 0:
                            time.sleep(30)
                    if answer_vlm is None:
                        raise RuntimeError(
                            "VLM returned no usable content after 3 attempts"
                        )
                    answer_vlm_path = "{}/p{}/{}/p{}_{}_{}_answer_vlm.md".format(model_dir, task_id, it, task_id, it, code_id)
                    with open(answer_vlm_path, "w") as f:
                        f.write(answer_vlm)
                    if args.cx_structured_fusion:
                        _vlm_label = "Structured Multimodal Diagnosis"
                    else:
                        _vlm_label = "Diagnosis" if args.exp4_cot else "Waveform Analysis"
                    execution_error_info += "\n\n{}:\n".format(_vlm_label) + answer_vlm
                
                new_prompt += "\n" + prompt_exe_error.replace("[ERROR]", execution_error_info)
                # complex 路由 B:附上求解器判决 + 裕度测量(basic 任务不会设置该变量,locals 保护)
                _rdcx = locals().get("route_decision_cx")
                if _rdcx is not None and getattr(_rdcx, "prompt", None):
                    new_prompt += "\n" + _rdcx.prompt + "\n"
                ftmp = open("{}/p{}/{}/execution_error_{}".format(model_dir, task_id, it, code_id), "w")
                ftmp.close()
            elif warning == 1:
                if route_decision is not None and route_decision.prompt:
                    # exp10 routed this to a STRUCTURAL fix: give ONLY the coherent structural
                    # instruction and SUPPRESS the op-point warning_message. The warning's
                    # "increase the gate voltage / adjust the bias" suggestion directly contradicts
                    # exp10's "don't retune values, change the structure" -> observed to confuse the
                    # model (retries crash / thrash). The exp10 prompt already carries the op-point
                    # localization, so it subsumes the warning.
                    new_prompt += route_decision.prompt + "\n\n"
                # --- exp6 钩子②：op-point 失败时，把模板化 warning 换成『预测vs实测 reconcile + DKI + plan-anchor』---
                elif args.exp6 or args.exp6_fb_only:
                    from experiments import exp6
                    recon = exp6.build_reconcile(answer, netlist_path, operating_point_path,
                                                 dki=not args.exp6_no_dki)
                    new_prompt += recon if recon else warning_message
                else:
                    warning_lines = warning_message.splitlines()
                    if len(warning_lines) > 15:
                        warning_message = '\n'.join(warning_lines[:15]) + "\n... (message truncated)"
                    new_prompt += warning_message
                ftmp = open("{}/p{}/{}/mosfet_connection_error_{}".format(model_dir, task_id, it, code_id), "w")
                ftmp.close()
            elif func_error == 1:
                if route_decision is not None and route_decision.prompt:
                    # Same as above: routed structural instruction only, suppress the func_error text.
                    new_prompt += route_decision.prompt + "\n\n"
                    new_prompt += "\nPlease rewrite the corrected complete code."
                else:
                    func_error_lines = func_error_message.splitlines()
                    if len(func_error_lines) > 15:
                        func_error_message = '\n'.join(func_error_lines[:15]) + "\n... (message truncated)"
                    new_prompt += func_error_message
                    new_prompt += "\nPlease rewrite the corrected complete code."
                ftmp = open("{}/p{}/{}/function_error_{}".format(model_dir, task_id, it, code_id), "w")
                ftmp.close()
            else:
                assert False

        if _cx_fresh_raw_prompt and _cx_fresh_raw_prompt not in new_prompt:
            new_prompt += "\n" + _cx_fresh_raw_prompt + "\n"

        # New, isolated Complex-B upper-bound arms close the old treatment hole:
        # raw deterministic route facts are appended after either runner error
        # branch.  The numeric-only control uses the same flag, so the human arm
        # differs only by the pre-frozen human payload.
        if task_type in complex_task_type and args.cx_route_payload_all_errors:
            _forced_cx_route = locals().get("route_decision_cx")
            if (
                    _forced_cx_route is not None
                    and getattr(_forced_cx_route, "label", None) == "B"
                    and getattr(_forced_cx_route, "prompt", None)
            ):
                if _forced_cx_route.prompt not in new_prompt:
                    new_prompt += "\n" + _forced_cx_route.prompt + "\n"
                _cx_treatment_dir = "{}/p{}/{}".format(model_dir, task_id, it)
                with open(
                        os.path.join(
                            _cx_treatment_dir,
                            "cx_route_payload_all_errors_{}".format(code_id),
                        ),
                        "w",
                ) as _cx_marker:
                    _cx_marker.write("label=B\n")

                if args.cx_human_payload:
                    from experiments import complex_human_oracle
                    _human_text, _human_sha = complex_human_oracle.load_and_format(
                        args.cx_human_payload, task_id, it
                    )
                    new_prompt += "\n" + _human_text + "\n"
                    with open(
                            os.path.join(
                                _cx_treatment_dir,
                                "cx_human_payload_{}.txt".format(code_id),
                            ),
                            "w",
                    ) as _human_marker:
                        _human_marker.write(
                            "annotation_sha256={}\nannotation_path={}\n\n{}".format(
                                _human_sha, args.cx_human_payload, _human_text
                            )
                        )

        # Persist the subprocess outcome separately from the legacy feedback
        # markers.  In particular, checker exit 2 is a functional FAIL, while
        # exit 1/timeout/simulator crashes are ERROR states.  The legacy
        # execution_error_* marker remains for prompt-flow compatibility.
        if task_type in complex_task_type:
            _run_outcome = dict(
                getattr(
                    run_code,
                    "last_result",
                    {"state": "UNKNOWN", "returncode": None, "source": "run_code"},
                )
            )
            _run_outcome.update(
                {
                    "schema_version": 1,
                    "task": int(task_id),
                    "case": int(it),
                    "retry": int(code_id),
                    "execution_error_flag": int(execution_error),
                    "simulation_error_flag": int(simulation_error),
                    "route_label": (
                        getattr(locals().get("route_decision_cx"), "label", None)
                    ),
                }
            )
            _run_outcome_path = os.path.join(
                model_dir,
                "p{}".format(task_id),
                str(it),
                "run_outcome_{}.json".format(code_id),
            )
            _run_outcome_tmp = _run_outcome_path + ".tmp"
            with open(_run_outcome_tmp, "w", encoding="utf-8") as _outcome_handle:
                json.dump(
                    _run_outcome,
                    _outcome_handle,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                _outcome_handle.write("\n")
            os.replace(_run_outcome_tmp, _run_outcome_path)

        token_info_path = f'{model_dir}/p{task_id}/{it}/token_info_retry{code_id}.txt'
        with open(token_info_path, 'w') as ftmp_write:
            ftmp_write.write(f"Retry: {code_id}\n")
            ftmp_write.write(f"Total tokens: {total_tokens}\n")
            ftmp_write.write(f"Total prompt tokens: {total_prompt_tokens}\n")
            ftmp_write.write(f"Total completion tokens: {total_completion_tokens}\n")
            ftmp_write.write(f"Status: Failed\n")
        
        code_id += 1
        if code_id >= args.num_of_retry:
            break
        messages.append({"role": "user", "content": new_prompt})

        retry = True
        while retry:
            try:
                completion = client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature
                )
                if completion is None or type(completion) == str or completion.choices[0].message.content is None:
                    time.sleep(30)
                else:
                    break
            except openai.APIStatusError as e:
                print("Encountered an APIStatusError. Details:")
                print(e)
                time.sleep(30)

        fwrite_input.write("\n----------\n")
        fwrite_input.write(new_prompt)
        fwrite_input.flush()

        if "gpt" in args.model or "gemini" in args.model or "deepseek" in args.model or "qwen" in args.model.lower() or "claude" in args.model.lower() or "o1" in args.model:
            answer = completion.choices[0].message.content
        else:
            answer = completion['message']['content']
        
        if hasattr(completion, 'usage'):
            total_tokens += completion.usage.total_tokens
            total_prompt_tokens += completion.usage.prompt_tokens
            total_completion_tokens += completion.usage.completion_tokens
            print(f"\n=== Token Usage (Retry {code_id}) ===")
            print(f"Prompt tokens: {completion.usage.prompt_tokens}")
            print(f"Completion tokens: {completion.usage.completion_tokens}")
            print(f"Total tokens: {completion.usage.total_tokens}")
            print(f"Cumulative total: {total_tokens}")
            print(f"===================================\n")

        fwrite_output.write("\n----------\n")
        fwrite_output.write(answer)

        empty_code_error,         raw_code = extract_code(answer)

        operating_point_path = "{}/p{}/{}/p{}_{}_{}_op.txt".format(model_dir, task_id, it, task_id, it, code_id)
        if "simulator = circuit.simulator()" not in raw_code:
            raw_code += "\nsimulator = circuit.simulator()\n"
        code = raw_code + pyspice_template.replace("[OP_PATH]", operating_point_path)

    fwrite = open('{}/p{}/{}/p{}_{}_messages.txt'.format(model_dir, task_id, it, task_id, it), 'w')
    fwrite.write(str(messages))
    fwrite.close()
    fwrite_input.close()
    fwrite_output.close()

    final_token_summary_path = f'{model_dir}/p{task_id}/{it}/token_summary_final.txt'
    with open(final_token_summary_path, 'w') as f:
        f.write(f"Task ID: {task_id}\n")
        f.write(f"Iteration: {it}\n")
        f.write(f"Total retries: {code_id}\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"Total tokens used: {total_tokens}\n")
        f.write(f"Total prompt tokens: {total_prompt_tokens}\n")
        f.write(f"Total completion tokens: {total_completion_tokens}\n")
        f.write(f"=" * 50 + "\n")

    print(f"\n=== Final Token Usage Summary ===")
    print(f"Total retries: {code_id}")
    print(f"Total prompt tokens: {total_prompt_tokens}")
    print(f"Total completion tokens: {total_completion_tokens}")
    print(f"Total tokens: {total_tokens}")
    print(f"Token info saved to: {final_token_summary_path}")
    print(f"================================\n")

    return money_quota

def get_retrieval(task, task_id):
    prompt = open('retrieval_prompt.md', 'r').read()
    prompt = prompt.replace('[TASK]', task)
    messages = [
            {"role": "system", "content": "You are an analog integrated circuits expert."},
            {"role": "user", "content": prompt}
        ]
    if "gpt" in args.model and args.retrieval:
        try:
            completion = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature
            )
        except openai.APIStatusError as e:
            print("Encountered an APIStatusError. Details:")
            print(e)
            print("sleep 30 seconds")
            time.sleep(30)
        answer = completion.choices[0].message.content
        fretre_path = os.path.join(args.model.replace("-", ""), f"p{str(task_id)}", "retrieve.txt")
        fretre = open(fretre_path, "w")
        fretre.write(answer)
        fretre.close()
        regex = r".*?```.*?\n(.*?)```"
        matches = re.finditer(regex, answer, re.DOTALL)
        first_match = next(matches, None)
        match_res = first_match.group(1)
        subcircuits = eval(match_res)
    else:
        # use default subcircuits
        subcircuits = [11]
    return subcircuits



def main():
    data_path = 'problem_set.tsv'
    df = pd.read_csv(data_path, delimiter='\t')
    remaining_money = 2
    for index, row in df.iterrows():
        circuit_id = row['Id']
        if circuit_id != args.task_id:
            continue
        for it in range(args.num_of_done, args.num_per_task):
            subcircuits = None
            work(row['Circuit'], row['Input'].strip(), row['Output'].strip(), circuit_id, it,
                 None, row['Type'], None, money_quota=remaining_money,
                 subcircuits=subcircuits, normal_vout=row['Normal'], testbench=row['Testbench'],
                 optimize=circuit_id > 50)


if __name__ == "__main__":
    main()
