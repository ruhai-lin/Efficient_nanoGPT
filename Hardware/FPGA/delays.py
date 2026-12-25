"""Copy the delays of VPR's SDF file into the routed netlist as #(.D(ps)) parameters.
Icarus Verilog cannot parse the SDF syntax that VPR writes, so we do not use $sdf_annotate.
usage: delays.py routed.sdf routed.v primitives.v out.v
"""
import re, sys
sdf, netlist, prims, out = sys.argv[1:]
delay = {}
for cell in open(sdf).read().split('(CELL\n')[1:]:
    name = re.search(r'\(INSTANCE (\S+)\)', cell).group(1).replace('\\', '')
    paths = [float(x) for l in cell.splitlines() if 'IOPATH' in l for x in re.findall(r':([\d.]+):', l)]
    delay[name] = round(max(paths))
used = 0
def add(m):
    global used
    d = delay[m['name']]; used += 1
    params = m['params']
    params = f"#(.D({d}))" if not params else params.rstrip()[:-1].rstrip() + f",\n        .D({d})\n    )"
    return f"    {m['type']} {params} \\{m['name']}  ("
text = re.sub(r"^    (?P<type>fpga_interconnect|LUT_K|DFF|multiply) (?P<params>#\(.*?\n    \))?\s*\\(?P<name>\S+)\s+\(", add, open(netlist).read(), flags=re.S | re.M)
p = open(prims).read()
for a, b in (('module fpga_interconnect(', 'module fpga_interconnect #(parameter D = 0) ('), ('assign dataout =', 'assign #(D) dataout ='),
             ('parameter K = 1,', 'parameter D = 0, K = 1,'), ('assign out = LUT_MASK', 'assign #(D) out = LUT_MASK'),
             ("parameter INITIAL_VALUE=1'b0", "parameter D = 0, INITIAL_VALUE=1'b0"),
             ('Q <= D;', 'Q <= #(DELAY) D;'), ('parameter WIDTH = 1\n) (\n    input [WIDTH-1:0] a,\n    input [WIDTH-1:0] b,\n    output [2', 'parameter D = 0, WIDTH = 1\n) (\n    input [WIDTH-1:0] a,\n    input [WIDTH-1:0] b,\n    output [2'),
             ('assign out = a * b', 'assign #(D) out = a * b')):
    assert a in p, a
    p = p.replace(a, b, 1)
# The DFF already has a port called D, so its delay parameter needs another name.
p = p.replace("parameter D = 0, INITIAL_VALUE", "parameter DELAY = 0, INITIAL_VALUE")
text = re.sub(r"(DFF #\([^;]*?)\.D\((\d+)\)", r"\1.DELAY(\2)", text)
open(out, 'w').write('`timescale 1ps/1ps\n' + p + text)
print(f'{used} of {len(delay)} cell delays applied')
