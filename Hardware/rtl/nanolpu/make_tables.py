#!/usr/bin/env python3
"""Writes tables.v: the two tables of nanogpt_int8.py as circuits."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(here, '..', '..', 'reference'))
from nanogpt_int8 import EXP, GUMBEL

def table(name, what, values, bits):
    port = f'output reg {"signed " if min(values) < 0 else ""}[{bits - 1}:0] y'
    rows = '\n'.join('        ' + ' '.join(f"8'd{i}: y = {'-' if v < 0 else ''}{bits}'{'s' if min(values) < 0 else ''}d{abs(v)};"
                                           for i, v in list(enumerate(values))[r:r + 8]) for r in range(0, 256, 8))
    return f'// {what}\nmodule {name} (input wire [7:0] i, {port});\n    always @* case (i)\n{rows}\n    endcase\nendmodule\n'

with open(os.path.join(here, 'tables.v'), 'w', newline='\n') as f:
    f.write('// Written by make_tables.py, do not edit.\n')
    f.write(table('exp_table', '127 * e^(-i/32)', EXP, 7))
    f.write(table('luck_table', 'random numbers with the Gumbel distribution, 32 means 1.0', GUMBEL, 9))
