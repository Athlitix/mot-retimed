#!/bin/sh
# Amendment 4 item 5(b)-(c): step-0 student ONLY, at 224 px, S-ctrl on dev m4/m2/m8; emits the decision JSON.
set -u
.venv/bin/python scripts/export_student.py --size 224 --out checkpoints/students_hf/vits-step0-224
for w in m4 m2 m8; do
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-a4-sctrl-vits-step0-224-$w" --machine laptop)
  if .venv/bin/python scripts/run_readout.py --model checkpoints/students_hf/vits-step0-224 --window $w --split dev --sctrl --tag _a1 > results/E4a4_step0_224_$w.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/vits-step0-224_a1/$w/dev --result "A4 step-0 S-ctrl at 224"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4a4_step0_224_$w.log --result "see log"
  fi
done
.venv/bin/python - <<'PY'
import json
from permahorizon.law.stats import load_rows, sctrl_stats
out = {w: sctrl_stats(load_rows("vits-step0-224_a1", w, "dev"), B=10000, seed=0) for w in ("m4", "m2", "m8")}
out["a4_adopt_224"] = bool(out["m4"]["pass_M"])
open("docs/results/E4/sctrl_students_dev_224.json", "w").write(json.dumps(out, indent=1, default=float))
print(json.dumps({w: {k: out[w][k] for k in ("n", "margin_oracle", "lift_oracle", "label")} for w in ("m4", "m2", "m8")}, default=float, indent=1))
print("a4_adopt_224 =", out["a4_adopt_224"])
PY
