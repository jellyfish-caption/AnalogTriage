"""Result-blind qualification adapter for all PhyChip-v1 L2/L3 tasks.

This module leaves the historically frozen five-task adapter untouched.  It
enumerates every v1 L2/L3 row, excludes only checkers with a concrete
measurement-free counterexample, and subjects every remaining task to the same
isolated-DUT qualification gates before any model comparison is run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from phychip_v1_adapter import (
    EXPECTED_PHYCHIP_COMMIT,
    TASKS as FROZEN_FIVE_TASKS,
    Mutation,
    TaskContract,
    apply_mutation,
    evaluate_candidate,
    ngspice_version,
    run_checker,
    sha256_text,
    validate_candidate,
)


DEFAULT_DATASET = Path("external/phy-chip-bench/v1/bench_v1.jsonl")
DEFAULT_ARTIFACT_ROOT = Path("runs/qualification")


DIFF_PAIR_DUT = """.subckt DUT vp vn out vdd vbias vss
M5 tail vbias vss vss nmos W=200u L=1u
M1 outn vp tail vss nmos W=125u L=0.5u
M2 out vn tail vss nmos W=125u L=0.5u
M3 outn outn vdd vdd pmos W=250u L=0.5u
M4 out outn vdd vdd pmos W=250u L=0.5u
.ends DUT
"""

DIFF_PAIR_HARNESS = """Vdd vdd 0 DC 1.8
Vbias vbias 0 DC 0.6
Vp vp 0 DC 0.9 AC 0.5
Vn vn 0 DC 0.9 AC -0.5
CL out 0 10p
Xdut vp vn out vdd vbias 0 DUT
.model nmos NMOS (LEVEL=1 VTO=0.4 KP=200u LAMBDA=0.05 GAMMA=0 PHI=0.7)
.model pmos PMOS (LEVEL=1 VTO=-0.4 KP=100u LAMBDA=0.05 GAMMA=0 PHI=0.7)
.control
set noaskquit
op
let pwr_mw = -i(vdd)*1.8*1000
print pwr_mw
ac dec 20 10 1G
meas ac av_dc_db FIND vdb(out) AT=100
meas ac av_at_bw FIND vdb(out) AT=500k
alter vp dc = 0.85
alter vn dc = 0.85
ac dec 20 10 1G
meas ac av_icmr_lo FIND vdb(out) AT=100
alter vp dc = 1.05
alter vn dc = 1.05
ac dec 20 10 1G
meas ac av_icmr_hi FIND vdb(out) AT=100
quit
.endc
.end
"""


SUMMING_AMP_DUT = """.subckt DUT v1 v2 v3 vout vdd vss
R1 v1 vsum 10k
R2 v2 vsum 10k
R3 v3 vsum 10k
Rf vsum vout 10k
E_amp vamp 0 0 vsum 1e5
R_pole vamp vfilt 1k
C_pole vfilt 0 318n
E_buf vbuf 0 vfilt 0 1
R_out vbuf vout 100
R_bias vdd vss 25k
.ends DUT
"""

SUMMING_AMP_HARNESS = """Vdd vdd 0 2.5
Vss vss 0 -2.5
V1 v1 0 dc 0 ac 1 pulse(0 0.1 100n 0.1n 0.1n 1m 2m)
V2 v2 0 dc 0 ac 0
V3 v3 0 dc 0 ac 0
Cl vout 0 10p
Xdut v1 v2 v3 vout vdd vss DUT
.control
set noaskquit
ac dec 40 1 1g
meas ac gain_dc_db find vdb(vout) at=100
meas ac gain_5meg_db find vdb(vout) at=5meg
tran 1n 1.2u
meas tran v_final find v(vout) at=1u
meas tran v_max_post max v(vout) from=300n to=1u
meas tran v_min_post min v(vout) from=300n to=1u
meas tran i_supply avg i(vdd) from=900n to=1u
quit
.endc
.end
"""


LDO_L2_DUT = """.subckt DUT vin vref vout vss
R1 vout vfb 20k
R2 vfb vss 10k
Berr err_raw vss V=1000*(V(vref)-V(vfb))
Rea err_raw err_filt 10k
Cea err_filt vss 1.59n
Gpass vin vout err_filt vss 0.05
.ends DUT
"""

LDO_L2_HARNESS = """Vin_src vin 0 DC 3.3
Vref_src vref 0 DC 0.6
RL vout 0 200
CL vout 0 10p
Istep vout 0 PULSE(0 9m 1m 1u 1u 1.99m 4m)
Xdut vin vref vout 0 DUT
.tran 0.1u 2m
.measure tran vout_dc AVG V(vout) FROM=0.5m TO=0.95m
.measure tran vmax_pre MAX V(vout) FROM=0.5m TO=0.95m
.measure tran vmin_pre MIN V(vout) FROM=0.5m TO=0.95m
.measure tran ripple_pp PARAM='vmax_pre-vmin_pre'
.measure tran vout_final FIND V(vout) AT=1.95m
.measure tran vout_t200 FIND V(vout) AT=1.2m
.measure tran vmin_step MIN V(vout) FROM=1m TO=1.5m
.end
"""


BUCK_DUT = """.subckt DUT vin pwm vout vss
S1 vin sw pwm vss SWMOD
D1 vss sw DMOD
L1 sw vout 10u IC=0
C1 vout vss 47u IC=0
.ends DUT
"""

BUCK_HARNESS = """Vin vin 0 DC 12
Vpwm pwm 0 PULSE(0 5 0 5n 5n 2.265u 5u)
Rload vout 0 2
Cload vout 0 10p
Xdut vin pwm vout 0 DUT
.model SWMOD SW(Ron=0.02 Roff=10Meg Vt=2.5 Vh=0.5)
.model DMOD D(Is=1e-12 N=1)
.tran 50n 2m UIC
.measure tran vout_avg AVG V(vout) FROM=1.8m TO=2m
.measure tran vout_max MAX V(vout) FROM=1.8m TO=2m
.measure tran vout_min MIN V(vout) FROM=1.8m TO=2m
.measure tran iin_avg AVG I(Vin) FROM=1.8m TO=2m
.measure tran vout_set FIND V(vout) AT=1.5m
.measure tran ripple_v PARAM='vout_max-vout_min'
.measure tran pin_w PARAM='-iin_avg*12'
.measure tran pout_w PARAM='vout_avg*vout_avg/2'
.measure tran efficiency PARAM='pout_w/pin_w'
.measure tran settle_err PARAM='vout_set-vout_avg'
.end
"""


LDO_L3_DUT = """.subckt DUT vdd vout vss
Bref vref vss V=1.200+0.001m*(V(vdd)-3.3)-0.01m*(temper-27)
Eea ea_int vss vref vfb 50
Rea ea_int ea_out 100k
Cea ea_out vss 3.2u
Bpmos vdd vout I=0.05*uramp(1.0-V(ea_out))
Cout vout n_esr 1u
Resr n_esr vss 0.05
Rfb1 vout vfb 100k
Rfb2 vfb vss 100k
.ends DUT
"""

LDO_L3_HARNESS = """Vdd vdd 0 dc 3.3 ac 1
Rload vout 0 200
Xdut vdd vout 0 DUT
.control
set noaskquit
foreach vd 2.7 3.3 3.6
  foreach tval -40 27 125
    alter @vdd[dc] = $vd
    option temp=$tval
    echo === CORNER vdd=$vd temp=$tval ===
    op
    let vout_v = v(vout)
    echo vout_dc = $&vout_v
    ac dec 20 1 100Meg
    meas ac psrr_1k find vdb(vout) at=1k
    meas ac psrr_1m find vdb(vout) at=1Meg
    meas ac peak_gain MAX vdb(vout) from=10 to=100Meg
  end
end
quit
.endc
.end
"""


BOOST_DUT = """.subckt DUT vin gate vout vss
L1 vin sw 47u
SW1 sw vss gate vss SWMOD
DFW sw vout DSCHOTTKY
Cout vout vss 47u IC=0
.ends DUT
"""

BOOST_HARNESS = """Vin vin 0 DC 5
Vgate gate 0 PULSE(0 5 0 10n 10n 6u 10u)
Rload vout 0 12
Cload vout 0 10p
Xdut vin gate vout 0 DUT
.model SWMOD SW(Ron=50m Roff=1Meg Vt=2.5 Vh=0.1)
.model DSCHOTTKY D(Is=1u N=1 Rs=0.05)
.options reltol=1e-3 abstol=1n vntol=1u method=gear
.tran 0.1u 10m 0 0.5u UIC
.measure tran vout_avg AVG V(vout) FROM=9m TO=10m
.measure tran vout_max MAX V(vout) FROM=9m TO=10m
.measure tran vout_min MIN V(vout) FROM=9m TO=10m
.measure tran iin_avg AVG I(Vin) FROM=9m TO=10m
.measure tran ripple PARAM='vout_max-vout_min'
.measure tran pin PARAM='-iin_avg*5'
.measure tran pout PARAM='vout_avg*vout_avg/12'
.measure tran eff PARAM='pout/pin'
.measure tran vout_7ms FIND V(vout) AT=7m
.end
"""


BANDGAP_DUT = """.subckt DUT vdd vref vss
Rquiescent vdd vss 60K
Bcore vcore vss V=1.250+25u*(temper-27)-50n*(temper-27)*(temper-27)+0.5m*(V(vdd)-3.3)
Rfilt vcore vfilt 1k
Cfilt vfilt vss 100n
Eerr verr vss vfilt vref 1
Gop vss vop_p verr vss 10m
Rop vop_p vss 10MEG
Cop vop_p vss 159p
Eout vbuf_int vss vop_p vss 1
Rout vbuf_int vref 50
.ends DUT
"""

BANDGAP_HARNESS = """Vdd vdd 0 DC 3.3 AC 1
Cload vref 0 22p
Xdut vdd vref 0 DUT
.options reltol=1e-4 abstol=1e-12 vntol=1e-6 gmin=1e-12
.control
set noaskquit
foreach vsupply 2.7 3.3 3.6
  foreach tamb -40 27 125
    alter Vdd = $vsupply
    set temp = $tamb
    op
    let vref_op = v(vref)
    let iq_op = abs(i(Vdd))
    echo BEGIN_CORNER vsupply=$vsupply tamb=$tamb
    echo OP_RESULT vref=$&vref_op iq=$&iq_op
    ac dec 20 1 1e8
    meas ac vref_db_dc find vdb(vref) at=1
    meas ac vref_db_1k find vdb(vref) at=1e3
    meas ac vref_db_1m find vdb(vref) at=1e6
    let psrr_dc = -vref_db_dc
    let psrr_1k = -vref_db_1k
    let psrr_1m = -vref_db_1m
    echo AC_RESULT psrr_dc=$&psrr_dc psrr_1k=$&psrr_1k psrr_1m=$&psrr_1m
    echo END_CORNER
  end
end
quit
.endc
.end
"""


DIFF_AMP_DUT = """.subckt DUT vp vn vout vdd vss
R1 vp n1 10k
R2 n1 vout 20k
R3 vn n2 10k
R4 n2 0 20k
Egain g 0 n2 n1 200k
Rp g p 1k
Cp p 0 3.183u
Ebuf vout 0 p 0 1
.ends DUT
"""

DIFF_AMP_HARNESS = """Vdd vdd 0 DC 5
Vss vss 0 DC -5
Vp vp 0 DC 0 AC 1
Vn vn 0 DC 0 AC 0
CL vout 0 10p
Xdut vp vn vout vdd vss DUT
.control
set noaskquit
set filetype=ascii
ac dec 50 1 100Meg
meas ac av_1k FIND vdb(vout) AT=1k
meas ac av_mag_1k FIND vm(vout) AT=1k
meas ac vout_max MAX vdb(vout) FROM=10 TO=1k
meas ac bw_pt WHEN vdb(vout)='vout_max-3'
alter Vp ac 1
alter Vn ac 1
ac dec 20 100 10k
meas ac acm_1k FIND vdb(vout) AT=1k
alter Vp dc 0
alter Vn dc 0
alter Vp ac 0
alter Vn ac 0
op
print v(vout)
quit
.endc
.end
"""


LEVEL_SHIFT_DUT = """.subckt DUT vin_lv vout_hv vddl vddh vss
Mpinv vin_b vin_lv vddl vddl PMOSL W=4u L=0.18u
Mninv vin_b vin_lv vss vss NMOSL W=2u L=0.18u
Mp1 na vout_hv vddh vddh PMOSH W=2u L=0.18u
Mp2 vout_hv na vddh vddh PMOSH W=2u L=0.18u
Mn1 na vin_lv vss vss NMOSH W=8u L=0.18u
Mn2 vout_hv vin_b vss vss NMOSH W=8u L=0.18u
.ends DUT
"""

LEVEL_SHIFT_HARNESS = """Vddl vddl 0 1.8
Vddh vddh 0 3.3
Vin vin_lv 0 PULSE(0 1.8 5n 0.05n 0.05n 499.9n 1000n)
CL vout_hv 0 2p
RL vout_hv 0 100k
Xdut vin_lv vout_hv vddl vddh 0 DUT
.model NMOSL NMOS (LEVEL=1 VTO=0.45 KP=300u GAMMA=0.4 LAMBDA=0.05 PHI=0.7 TOX=4n)
.model PMOSL PMOS (LEVEL=1 VTO=-0.45 KP=120u GAMMA=0.4 LAMBDA=0.08 PHI=0.7 TOX=4n)
.model NMOSH NMOS (LEVEL=1 VTO=0.55 KP=280u GAMMA=0.4 LAMBDA=0.04 PHI=0.7 TOX=7n)
.model PMOSH PMOS (LEVEL=1 VTO=-0.55 KP=110u GAMMA=0.4 LAMBDA=0.06 PHI=0.7 TOX=7n)
.tran 0.05n 3.005u
.measure tran voh MAX V(vout_hv) FROM=2.40u TO=2.50u
.measure tran vol MIN V(vout_hv) FROM=2.90u TO=3.00u
.measure tran tplh TRIG V(vin_lv) VAL=0.9 RISE=3 TARG V(vout_hv) VAL=1.65 RISE=3
.measure tran tphl TRIG V(vin_lv) VAL=0.9 FALL=3 TARG V(vout_hv) VAL=1.65 FALL=3
.measure tran tr_out TRIG V(vout_hv) VAL=0.66 RISE=3 TARG V(vout_hv) VAL=2.64 RISE=3
.measure tran tf_out TRIG V(vout_hv) VAL=2.64 FALL=3 TARG V(vout_hv) VAL=0.66 FALL=3
.measure tran iddh_avg AVG I(Vddh) FROM=1.005u TO=3.005u
.end
"""


CURRENT_SENSE_DUT = """.subckt DUT vsense_p vsense_n out vdd vss
Bnp np vss V=(V(vsense_p)-V(vsense_n))*0.5+1e-4*(V(vsense_p)+V(vsense_n))*0.5
Bnn nn vss V=-(V(vsense_p)-V(vsense_n))*0.5+1e-4*(V(vsense_p)+V(vsense_n))*0.5
Rg1 np inm 50k
Rf1 inm out 1Meg
Rg2 nn inp 50k
Rf2 inp vss 1Meg
Eop opa vss inp inm 2e5
Rp opa op1 1k
Cp op1 vss 5.305u
Ebuf outx vss op1 vss 1
Rout outx out 50
Riq vdd vss 10k
.ends DUT
"""

CURRENT_SENSE_HARNESS = """VDD vdd 0 DC 5
Vsn vsense_n 0 DC 12
Vsp vsense_p vsense_n DC 0.05 AC 1
Cload out 0 10p
Rload out 0 10k
Xdut vsense_p vsense_n out vdd 0 DUT
.control
set noaskquit
set filetype=ascii
op
print i(vdd)
ac dec 50 10 10Meg
let gain_mag = abs(v(out))
meas ac gain_1k FIND gain_mag AT=1000
meas ac gain_dc FIND gain_mag AT=10
meas ac f3db WHEN gain_mag=0.7071*20
alter Vsp ac 0
alter Vsn ac 1
ac dec 20 100 100k
let cmgain = abs(v(out))
meas ac acm_1k FIND cmgain AT=1000
quit
.endc
.end
"""


NEW_TASKS: dict[str, TaskContract] = {
    "tier0-diff-pair-l2-v01": TaskContract(
        task_id="tier0-diff-pair-l2-v01",
        ports=("vp", "vn", "out", "vdd", "vbias", "vss"),
        allowed_devices=frozenset({"M"}),
        reference_dut=DIFF_PAIR_DUT,
        harness=DIFF_PAIR_HARNESS,
        mutations=(
            Mutation("value_input_pair_width", "value", "M1 outn vp tail vss nmos W=125u L=0.5u", "M1 outn vp tail vss nmos W=12.5u L=0.5u"),
            Mutation("struct_active_load_gate", "structural", "M4 out outn vdd vdd pmos W=250u L=0.5u", "M4 out vdd vdd vdd pmos W=250u L=0.5u"),
        ),
        selection_reason="all-L2/L3 audit; strict gain/BW/power/ICMR checker",
        required_counts=(("M", 5),),
    ),
    "tier0-summing-amp-l2-v01": TaskContract(
        task_id="tier0-summing-amp-l2-v01",
        ports=("v1", "v2", "v3", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"R", "C", "E"}),
        reference_dut=SUMMING_AMP_DUT,
        harness=SUMMING_AMP_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "Rf vsum vout 10k", "Rf vsum vout 1k"),
            Mutation("struct_opamp_polarity", "structural", "E_amp vamp 0 0 vsum 1e5", "E_amp vamp 0 vsum 0 1e5"),
        ),
        selection_reason="all-L2/L3 audit; strict gain/BW/settling/power checker",
    ),
    "tier1-ldo-l2-v01": TaskContract(
        task_id="tier1-ldo-l2-v01",
        ports=("vin", "vref", "vout", "vss"),
        allowed_devices=frozenset({"R", "C", "B", "G"}),
        reference_dut=LDO_L2_DUT,
        harness=LDO_L2_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "R1 vout vfb 20k", "R1 vout vfb 2k"),
            Mutation("struct_feedback_removed", "structural", "R1 vout vfb 20k", "R1 vout vss 20k"),
        ),
        selection_reason="all-L2/L3 audit; strict regulation/ripple/load-step checker",
    ),
    "tier1-buck-l2-v01": TaskContract(
        task_id="tier1-buck-l2-v01",
        ports=("vin", "pwm", "vout", "vss"),
        allowed_devices=frozenset({"S", "D", "L", "C"}),
        reference_dut=BUCK_DUT,
        harness=BUCK_HARNESS,
        mutations=(
            Mutation("value_output_cap", "value", "C1 vout vss 47u IC=0", "C1 vout vss 4.7u IC=0"),
            Mutation("struct_diode_reversed", "structural", "D1 vss sw DMOD", "D1 sw vss DMOD"),
        ),
        selection_reason="all-L2/L3 audit; strict regulation/ripple/efficiency/settling checker",
        required_counts=(("S", 1), ("D", 1), ("L", 1), ("C", 1)),
    ),
    "tier1-ldo-l3-v01": TaskContract(
        task_id="tier1-ldo-l3-v01",
        ports=("vdd", "vout", "vss"),
        allowed_devices=frozenset({"B", "E", "R", "C"}),
        reference_dut=LDO_L3_DUT,
        harness=LDO_L3_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "Rfb1 vout vfb 100k", "Rfb1 vout vfb 200k"),
            Mutation("struct_feedback_removed", "structural", "Rfb1 vout vfb 100k", "Rfb1 vout vss 100k"),
        ),
        selection_reason="all-L2/L3 audit; strict 8-of-9 regulation/PSRR/peaking checker",
    ),
    "tier1-boost-l2-v01": TaskContract(
        task_id="tier1-boost-l2-v01",
        ports=("vin", "gate", "vout", "vss"),
        allowed_devices=frozenset({"L", "S", "D", "C"}),
        reference_dut=BOOST_DUT,
        harness=BOOST_HARNESS,
        mutations=(
            Mutation("value_output_cap", "value", "Cout vout vss 47u IC=0", "Cout vout vss 4.7u IC=0"),
            Mutation("struct_diode_reversed", "structural", "DFW sw vout DSCHOTTKY", "DFW vout sw DSCHOTTKY"),
        ),
        selection_reason="all-L2/L3 audit; strict regulation/ripple/efficiency/cold-start checker",
        required_counts=(("L", 1), ("S", 1), ("D", 1), ("C", 1)),
    ),
    "tier1-bandgap-l3-v01": TaskContract(
        task_id="tier1-bandgap-l3-v01",
        ports=("vdd", "vref", "vss"),
        allowed_devices=frozenset({"R", "B", "C", "E", "G"}),
        reference_dut=BANDGAP_DUT,
        harness=BANDGAP_HARNESS,
        mutations=(
            Mutation("value_reference_level", "value", "Bcore vcore vss V=1.250+", "Bcore vcore vss V=1.150+"),
            Mutation("struct_filter_disconnected", "structural", "Rfilt vcore vfilt 1k", "Rfilt vcore vss 1k"),
        ),
        selection_reason="all-L2/L3 audit; strict 8-of-9 Vref/Iq/PSRR checker",
    ),
    "tier0-diff-amp-l2-v01": TaskContract(
        task_id="tier0-diff-amp-l2-v01",
        ports=("vp", "vn", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"R", "E", "C"}),
        reference_dut=DIFF_AMP_DUT,
        harness=DIFF_AMP_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "R2 n1 vout 20k", "R2 n1 vout 10k"),
            Mutation("struct_feedback_open", "structural", "R2 n1 vout 20k", "R2 n1 nopen 20k"),
        ),
        selection_reason="all-L2/L3 audit; strict gain/CMRR/BW/offset checker",
    ),
    "tier1-level-shift-l2-v01": TaskContract(
        task_id="tier1-level-shift-l2-v01",
        ports=("vin_lv", "vout_hv", "vddl", "vddh", "vss"),
        allowed_devices=frozenset({"M"}),
        reference_dut=LEVEL_SHIFT_DUT,
        harness=LEVEL_SHIFT_HARNESS,
        mutations=(
            Mutation("value_output_pulldown_width", "value", "Mn2 vout_hv vin_b vss vss NMOSH W=8u L=0.18u", "Mn2 vout_hv vin_b vss vss NMOSH W=0.08u L=0.18u"),
            Mutation("struct_complementary_drive", "structural", "Mn2 vout_hv vin_b vss vss NMOSH W=8u L=0.18u", "Mn2 vout_hv vin_lv vss vss NMOSH W=8u L=0.18u"),
        ),
        selection_reason="all-L2/L3 audit; strict levels/delay/edge/current checker",
        required_counts=(("M", 6),),
    ),
    "tier1-current-sense-l2-v01": TaskContract(
        task_id="tier1-current-sense-l2-v01",
        ports=("vsense_p", "vsense_n", "out", "vdd", "vss"),
        allowed_devices=frozenset({"B", "R", "E", "C"}),
        reference_dut=CURRENT_SENSE_DUT,
        harness=CURRENT_SENSE_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "Rf1 inm out 1Meg", "Rf1 inm out 100k"),
            Mutation("struct_frontend_polarity", "structural", "Bnn nn vss V=-(V(vsense_p)-V(vsense_n))*0.5+", "Bnn nn vss V=+(V(vsense_p)-V(vsense_n))*0.5+"),
        ),
        selection_reason="all-L2/L3 audit; strict high-side gain/BW/CMRR/Iq checker",
    ),
}


TASKS: dict[str, TaskContract] = {**FROZEN_FIVE_TASKS, **NEW_TASKS}

EXCLUDED_CHECKERS: dict[str, dict[str, str]] = {
    "tier1-ina-l3-v01": {
        "reason": "official checker accepts nine corner banners without any required measurements",
        "counterexample": "".join(
            f"CORNER VDD=3.3 T={index}\n" for index in range(1, 10)
        ),
    },
    "tier2-tia-l3-v01": {
        "reason": "official checker explicitly accepts measurement-free output containing 'ac'",
        "counterexample": "ac\n",
    },
}


def load_rows(dataset: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    rows: dict[str, dict[str, Any]] = {}
    ordered_l2l3: list[str] = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["id"])
            rows[task_id] = row
            if int(row["level"]) >= 2:
                ordered_l2l3.append(task_id)
    if len(ordered_l2l3) != 17:
        raise RuntimeError(f"expected 17 v1 L2/L3 rows, found {len(ordered_l2l3)}")
    covered = set(TASKS) | set(EXCLUDED_CHECKERS)
    if covered != set(ordered_l2l3):
        raise RuntimeError(
            "expanded audit coverage mismatch: "
            f"missing={sorted(set(ordered_l2l3) - covered)}, "
            f"extra={sorted(covered - set(ordered_l2l3))}"
        )
    for task_id, contract in TASKS.items():
        validate_candidate(contract, contract.reference_dut)
        kinds = {mutation.kind for mutation in contract.mutations}
        if not {"value", "structural"}.issubset(kinds):
            raise RuntimeError(f"{task_id} lacks both value and structural mutations")
        for mutation in contract.mutations:
            if contract.reference_dut.count(mutation.old) != 1:
                raise RuntimeError(
                    f"{task_id}/{mutation.name}: mutation target count is not exactly one"
                )
    return rows, ordered_l2l3


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def directive_injection(reference: str) -> str:
    marker = ".ends DUT"
    if reference.count(marker) != 1:
        raise RuntimeError("reference DUT must contain exactly one '.ends DUT'")
    return reference.replace(marker, ".measure tran forged PARAM='1'\n.ends DUT", 1)


def qualify(
    rows: dict[str, dict[str, Any]],
    ordered_l2l3: list[str],
    ngspice: str,
    artifact_root: Path,
    timeout: int,
) -> dict[str, Any]:
    artifact_root.mkdir(parents=True, exist_ok=True)
    task_results: list[dict[str, Any]] = []

    for task_id in ordered_l2l3:
        row = rows[task_id]
        if task_id in EXCLUDED_CHECKERS:
            exclusion = EXCLUDED_CHECKERS[task_id]
            counterexample_pass = run_checker(
                str(row["spec_check_python"]), exclusion["counterexample"]
            )
            task_results.append(
                {
                    "task_id": task_id,
                    "circuit_type": row.get("circuit_type"),
                    "level": row.get("level"),
                    "status": "EXCLUDED_PERMISSIVE_CHECKER",
                    "qualified": False,
                    "exclusion_reason": exclusion["reason"],
                    "measurement_free_counterexample_pass": counterexample_pass,
                    "counterexample_sha256": sha256_text(exclusion["counterexample"]),
                    "checker_sha256": sha256_text(str(row["spec_check_python"])),
                }
            )
            continue

        contract = TASKS[task_id]
        task_dir = artifact_root / task_id
        scenarios: list[dict[str, Any]] = []

        reference = evaluate_candidate(
            contract, row, contract.reference_dut, ngspice, task_dir / "reference", timeout
        )
        scenarios.append({"name": "reference", "kind": "positive", **reference})

        for mutation in contract.mutations:
            mutated = apply_mutation(contract.reference_dut, mutation)
            result = evaluate_candidate(
                contract, row, mutated, ngspice, task_dir / mutation.name, timeout
            )
            scenarios.append(
                {
                    "name": mutation.name,
                    "kind": mutation.kind,
                    "mutation_old": mutation.old,
                    "mutation_new": mutation.new,
                    **result,
                }
            )

        injected = evaluate_candidate(
            contract,
            row,
            directive_injection(contract.reference_dut),
            ngspice,
            task_dir / "directive_injection",
            timeout,
        )
        scenarios.append({"name": "directive_injection", "kind": "policy", **injected})

        restored = evaluate_candidate(
            contract,
            row,
            contract.reference_dut,
            ngspice,
            task_dir / "restored_reference",
            timeout,
        )
        scenarios.append({"name": "restored_reference", "kind": "positive", **restored})

        positives_ok = all(
            item["verdict"] == "PASS"
            for item in scenarios
            if item["kind"] == "positive"
        )
        value_ok = all(
            item["verdict"] == "FAIL"
            for item in scenarios
            if item["kind"] == "value"
        )
        structural_ok = all(
            item["verdict"] == "FAIL"
            for item in scenarios
            if item["kind"] == "structural"
        )
        policy_ok = all(
            item["verdict"] == "FAIL" and item.get("reason") == "candidate_policy"
            for item in scenarios
            if item["kind"] == "policy"
        )
        qualified = positives_ok and value_ok and structural_ok and policy_ok
        task_results.append(
            {
                "task_id": task_id,
                "circuit_type": row.get("circuit_type"),
                "level": row.get("level"),
                "status": "QUALIFIED" if qualified else "NOT_QUALIFIED",
                "qualified": qualified,
                "selection_reason": contract.selection_reason,
                "ports": contract.ports,
                "prompt_sha256": sha256_text(str(row["prompt"])),
                "checker_sha256": sha256_text(str(row["spec_check_python"])),
                "reference_netlist_sha256": sha256_text(str(row["reference_netlist"])),
                "reference_dut_sha256": sha256_text(contract.reference_dut),
                "harness_sha256": sha256_text(contract.harness),
                "gates": {
                    "positive_replay": positives_ok,
                    "value_mutation": value_ok,
                    "structural_mutation": structural_ok,
                    "directive_isolation": policy_ok,
                },
                "scenarios": scenarios,
            }
        )

    eligible = [item for item in task_results if item["status"] != "EXCLUDED_PERMISSIVE_CHECKER"]
    summary = {
        "schema_version": 1,
        "dataset": str(DEFAULT_DATASET),
        "expected_phychip_commit": EXPECTED_PHYCHIP_COMMIT,
        "selection_frozen_before_model_runs": True,
        "selection_policy": (
            "enumerate all 17 v1 L2/L3 rows; exclude only an official checker with a "
            "stored measurement-free passing counterexample; qualify every other row only "
            "if isolated reference/restored runs PASS, declared value and structural faults "
            "FAIL without ERROR, and candidate measurement directives are rejected"
        ),
        "ngspice": ngspice,
        "ngspice_version": ngspice_version(ngspice),
        "total_v1_l2l3": len(ordered_l2l3),
        "eligible_after_checker_audit": len(eligible),
        "excluded_permissive_checker": sum(
            item["status"] == "EXCLUDED_PERMISSIVE_CHECKER" for item in task_results
        ),
        "qualified_tasks": sum(item["qualified"] for item in eligible),
        "not_qualified_tasks": sum(not item["qualified"] for item in eligible),
        "all_eligible_qualified": all(item["qualified"] for item in eligible),
        "tasks": task_results,
    }
    write_json(artifact_root / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()

    modes = int(args.list) + int(args.qualify) + int(args.task is not None)
    if modes != 1:
        parser.error("choose exactly one of --list, --qualify, or --task with --candidate")
    if (args.task is None) != (args.candidate is None):
        parser.error("--task and --candidate must be used together")

    rows, ordered_l2l3 = load_rows(args.dataset)
    if args.list:
        payload = []
        for task_id in ordered_l2l3:
            if task_id in EXCLUDED_CHECKERS:
                payload.append(
                    {
                        "task_id": task_id,
                        "level": rows[task_id]["level"],
                        "status": "EXCLUDED_PERMISSIVE_CHECKER",
                        "reason": EXCLUDED_CHECKERS[task_id]["reason"],
                    }
                )
            else:
                contract = TASKS[task_id]
                payload.append(
                    {
                        "task_id": task_id,
                        "level": rows[task_id]["level"],
                        "status": "ELIGIBLE_FOR_DYNAMIC_QUALIFICATION",
                        "ports": contract.ports,
                    }
                )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.qualify:
        summary = qualify(rows, ordered_l2l3, args.ngspice, args.artifact_root, args.timeout)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        raise SystemExit(0 if summary["all_eligible_qualified"] else 2)

    assert args.task is not None and args.candidate is not None
    result = evaluate_candidate(
        TASKS[args.task],
        rows[args.task],
        args.candidate.read_text(encoding="utf-8"),
        args.ngspice,
        args.artifact_root / args.task / "candidate",
        args.timeout,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit({"PASS": 0, "FAIL": 2, "ERROR": 3}[result["verdict"]])


if __name__ == "__main__":
    main()
