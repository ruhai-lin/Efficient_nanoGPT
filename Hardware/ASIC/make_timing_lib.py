"""Extract the used sky130 cells: combinational cells keep their specify delays
(for SDF glitches); flip-flops use the functional model, because Icarus does not
drive the *_delayed signals of the timing model."""
import re, sys
lib, netlist, out = sys.argv[1:4]
src = open(lib).read()
used = {re.sub(r'^sky130_(fd|ef)_sc_hd__', '', c) for c in re.findall(r'^\s*(sky130_\w+)\s', open(netlist).read(), re.M)}
blocks = dict((m.group(1).lower(), m.group(0)) for m in re.finditer(
    r'`ifndef SKY130_[EF][FD]_SC_HD__(\w+)_V\n.*?`endif\s*//\s*SKY130_[EF][FD]_SC_HD__\1_V', src, re.S))
want = []
for c in sorted(used):
    if c in blocks: want.append(c)
    else: print('no model, must be a filler:', c)
with open(out, 'w') as f:
    f.write('`define UNIT_DELAY #0.3\n')
    for k in want:
        seq = k.startswith(('df', 'edf', 'sdf'))
        f.write('`define FUNCTIONAL\n' if seq else '`undef FUNCTIONAL\n'); f.write(blocks[k] + '\n')
    f.write('module sky130_ef_sc_hd__decap_12; endmodule\n')  # filler, no logic
print(len(want), 'cell models')
