# Frozen generated probes

Each `*_probe_gen.py` file is a canonical ProbGen output. Its adjacent
`.FROZEN` marker records that the generated module passed the agreement gate
before it was made available to the router. A probe returns measured facts,
signed margins, and a three-state verdict; it does not replace the official
checker as the success oracle.

Validation-row paths inside the release markers are normalized to
`validation_only/`. Candidate hashes, labels, agreement scores, margins, and
reports are unchanged; only historical run-directory prefixes are removed.

The canonical probes are used directly in normal runs. Regeneration is an
optional offline procedure and incurs a model-provider cost. Write regenerated
probes to a new directory under `runs/`; do not overwrite this snapshot.

The `phychip_v1/` subdirectory contains the three generated probes for the
strict transistor-level PhyChip scope. Its structural-diagnosis qualification
file is a separate candidate-independent check and is marked `.QUALIFIED`.

The native probes cover the Basic checker families used by the AnalogCoder-Pro
tasks. Their historical filenames are retained because `exp10_route.py`
registers them explicitly.
