Vdd Vdd 0 5.0
Vin Vin 0 0.0
M1 Vout 0 Vdd Vdd pmos_model l=1e-06 w=2e-05
M2 Vout 0 0 0 nmos_model l=1e-06 w=1e-05
.model nmos_model nmos (kp=0.0001 level=1 vto=0.5)
.model pmos_model pmos (kp=5e-05 level=1 vto=-0.5)
