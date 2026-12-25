#!/usr/bin/env bash
# Post-layout energy of one 8-bit MAC on sky130. Runs inside the IIC-OSIC-TOOLS container, see README.md.
set -euo pipefail
cd "$(dirname "$0")"
export PDK=sky130A STD_CELL_LIBRARY=sky130_fd_sc_hd
V=$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog
N=runs/asic/final/nl/mac8.nl.v
if [ "${SKIP_PNR:-0}" != 1 ]; then
  echo "[1/3] Drawing and checking the chip. This takes a few minutes."
  librelane --manual-pdk --pdk-root "$PDK_ROOT" --pdk sky130A --scl sky130_fd_sc_hd \
    --run-tag asic --overwrite config.json > librelane.log 2>&1 || { tail -20 librelane.log; exit 1; }
fi
echo "[2/3] Simulating the finished chip and calculating its power"
python3 make_timing_lib.py $V/sky130_fd_sc_hd.v $N cells_timing.v
SDF=$PWD/$(ls runs/asic/final/sdf/nom_tt*/*.sdf)
# zero: no gate delays, so no glitches. sdf: extracted gate delays, glitches included.
sim() { # name, cell library, iverilog options...
  local name=$1 lib=$2; shift 2; mkdir -p sim_$name
  iverilog -g2012 "$@" -o sim_$name/gl.vvp $V/primitives.v $lib $N ../rtl/mac8_tb.v > sim_$name/compile.txt 2>&1
  (cd sim_$name && vvp gl.vvp > log.txt 2>&1)
  grep -q "errors=0" sim_$name/log.txt || { echo "simulation $name failed"; exit 1; }
  VCD=sim_$name/mac8.vcd sta -exit power.tcl > power_$name.txt 2>&1
  rm sim_$name/mac8.vcd
}
sim zero $V/sky130_fd_sc_hd.v -DFUNCTIONAL -DUNIT_DELAY=#0 & p1=$!
sim sdf cells_timing.v -gspecify -Ttyp "-DSDF=\"$SDF\"" -DSDF_SCOPE=dut & p2=$!
wait $p1; wait $p2
echo "[3/3] Energy per MAC"
python3 - <<'P' | tee energy.txt
import json, re
T = 20e-9  # clock period; one MAC per cycle
w = lambda f: float(re.search(r'^Total\s+\S+\s+\S+\s+\S+\s+(\S+)', open(f).read(), re.M).group(1))
rows = (('tool default activity', json.load(open('runs/asic/final/metrics.json'))['power__total']),
        ('simulated, no glitches', w('power_zero.txt')), ('simulated, with glitches', w('power_sdf.txt')))
for name, p in rows: print(f'{name:26s} {p*1e6:7.1f} uW {p*T*1e12:6.2f} pJ/MAC')
P
# A container runs as root. Give the results to the owner of this script.
[ "$(id -u)" != 0 ] || chown -R --reference=run.sh runs sim_* power_*.txt cells_timing.v energy.txt librelane.log 2>/dev/null || true
