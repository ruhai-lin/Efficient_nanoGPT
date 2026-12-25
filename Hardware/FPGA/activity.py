"""Replace VTR's assumed net activity with activity measured in simulation.

VPR wants two numbers per net: the fraction of time it is high, and its average
number of transitions per clock cycle.  usage: activity.py sim.vcd old.act new.act cycles
"""
import re, sys
vcd, old, new, cycles = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

wanted, state, t, t0, body = {}, {}, 0, None, False
for line in open(vcd):
    if not body:
        m = re.match(r'\s*\$var \S+ 1 (\S+) \\?(\S+)', line)
        if m and '_output_' in m.group(2):
            wanted.setdefault(m.group(1), []).append(m.group(2))
        body = line.startswith('$enddefinitions')
        continue
    c = line[0]
    if c == '#':
        t = int(line[1:]); t0 = t if t0 is None else t0
    elif c in '01xz' and line[1:].strip() in wanted:
        k = line[1:].strip(); s = state.get(k)            # [value, since, toggles, high time]
        if s is None: state[k] = [c, t, 0, 0]
        elif s[0] != c:
            if s[0] == '1': s[3] += t - s[1]
            s[2] += 1; s[0], s[1] = c, t
measured = {}
for k, names in wanted.items():
    v, since, toggles, high = state.get(k, ['0', t, 0, 0])
    if v == '1': high += t - since
    for n in names:
        m = re.match(r'(lut_|latch_|multiply_)?(.*)_output_(\d+)_(\d+)$', n)
        net = re.sub(r'\[0\]$', f'[{m.group(4)}]', m.group(2)) if m.group(1) == 'multiply_' else m.group(2)
        measured[net] = (high / (t - t0), toggles / cycles)
hit, missing = 0, []
with open(new, 'w') as f:
    for line in open(old):
        net, p, d = line.split()
        if net in measured: p, d = measured[net]; hit += 1
        elif not re.match(r'\$mul~\d+\[(1[6-9]|[2-7]\d)\]$', net): missing.append(net)   # 8x8 uses out[15:0]
        else: p, d = 0, 0
        f.write(f'{net} {float(p):.6f} {float(d):.6f}\n')
print(f'{hit} nets measured, {len(missing)} without a routed counterpart kept at the VTR estimate')
