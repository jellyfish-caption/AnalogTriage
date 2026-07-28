# Native checker map

`problem_set.tsv` assigns each native task a circuit-family name. `run.py`
loads the matching checker in this directory after generating a candidate.

Files with the family name alone are the inherited AnalogCoder-Pro checkers.
Three suffixed files have narrower roles:

- `CurrentMirror_fixed.py` is the audited current-mirror checker used by the
  paired AnalogTriage comparison when `--use_fixed_checker` is enabled.
- `Oscillator_margin.py` and `Schmitt_margin.py` expose continuous margins for
  numerical search; final acceptance still uses the corresponding family
  checker.

Checker exit state is preserved as `PASS`, `FAIL`, or `ERROR`. A simulator or
checker crash is not converted into a functional failure.
