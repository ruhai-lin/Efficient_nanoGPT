#!/usr/bin/env bash
# Energy of one 8-bit MAC on a generic 130 nm FPGA. README.md explains how to install VTR and start this script.
set -euo pipefail
cd "$(dirname "$0")"
VTR_ROOT=${VTR_ROOT:-$HOME/vtr}
[ -x "$VTR_ROOT/vpr/vpr" ] || { echo "VTR not found in $VTR_ROOT. Set VTR_ROOT to the folder where you installed it."; exit 1; }
PATH="$VTR_ROOT/.venv/bin:$VTR_ROOT/vtr_flow/scripts:$PATH"   # for this script only
VTR=$VTR_ROOT/vtr_flow
ARCH=$VTR/arch/power/k6_N10_I40_Fi6_L4_frac0_ff1_130nm.xml
TECH=$VTR/tech/PTM_130nm/130nm.xml
rm -rf build; mkdir -p build; cd build
{ echo '`define UNSIGNED_MULTIPLIER'; cat ../../rtl/mac8.v; } > mac8.v
echo "[1/3] Fitting the circuit onto the FPGA"
# 1. Synthesis, placement, routing and power with VTR's assumed activity.
run_vtr_flow.py $PWD/mac8.v $ARCH -power -cmos_tech $TECH -temp_dir $PWD/vtr \
  --gen_post_synthesis_netlist on --route_chan_width 60 > flow.log 2>&1 || { tail flow.log; exit 1; }
cp vtr/mac8.power default.power; cp vtr/mac8.act default.act
echo "[2/3] Simulating the finished circuit"
# 2. Simulate the routed netlist with the same inputs as the ASIC flow.
#    Icarus needs numeric delays, matching port names and no X on unused LUT pins.
sed -E '/^ *specify/,/endspecify/d' $VTR/primitives.v > prims.v
sed -E "s/^module mac8 /module mac8_routed /; s/1'bX/1'b0/g; s/\.clock\(/.clk(/" vtr/mac8_post_synthesis.v > routed.v
python3 - > wrapper.v <<'P'
ports = ['.\\clk (clk)', '.\\clear (clear)'] + [f'.\\{n}~{i} ({n}[{i}])' for n, w in (('a', 8), ('b', 8), ('acc', 24)) for i in range(w)]
print('`timescale 1ps/1ps\nmodule mac8(input clk, input clear, input [7:0] a, input [7:0] b, output [23:0] acc);')
print('  mac8_routed r (' + ', '.join(ports) + ');\nendmodule')
P
python3 ../delays.py vtr/mac8_post_synthesis.sdf routed.v prims.v routed_delays.v
sim() { # name, Verilog files of the routed design
  mkdir -p $1; local n=$1; shift
  iverilog -g2012 -o $n/s.vvp "$@" wrapper.v ../../rtl/mac8_tb.v > $n/compile.txt 2>&1 || { head $n/compile.txt; return 1; }
  (cd $n && vvp s.vvp > log.txt 2>&1); grep -q "errors=0" $n/log.txt || { echo "simulation $n failed"; tail -3 $n/log.txt; return 1; }
  python3 ../activity.py $n/mac8.vcd default.act $n/mac8.act 10000; rm $n/mac8.vcd
  cp -r vtr $n/vtr; cp $n/mac8.act $n/vtr/mac8.act
  (cd $n/vtr && $VTR_ROOT/vpr/vpr $(basename $ARCH) mac8 --circuit_file mac8.pre-vpr.blif --route_chan_width 60 --power --tech_properties $TECH > vpr2.log 2>&1)
  cp $n/vtr/mac8.power $n.power
}
sim zero prims.v routed.v
sim delays routed_delays.v
echo "[3/3] Energy per MAC"
# 3. Energy per MAC: dynamic energy does not depend on the clock, static energy does.
python3 - <<'P' | tee ../energy.txt
import re
T = 20e-9  # same 50 MHz clock as the ASIC flow
for name, f in (('VTR default activity', 'default'), ('simulated, no glitches', 'zero'), ('simulated, with glitches', 'delays')):
    s = open(f + '.power').read()
    tcrit = float(re.search(r'Critical Path: (\S+)', s).group(1))
    total, _, dyn = map(float, re.search(r'^Total\s+(\S+)\s+(\S+)\s+(\S+)', s, re.M).groups())
    ed, es = total * dyn * tcrit * 1e12, total * (1 - dyn) * T * 1e12
    print(f'{name:26s} dynamic {ed:6.2f} + static {es:6.2f} = {ed + es:6.2f} pJ/MAC   (max {1e-6/tcrit:.0f} MHz)')
P
# A container runs as root. Give the results to the owner of this script.
cd ..
[ "$(id -u)" != 0 ] || chown -R --reference=run.sh build energy.txt
