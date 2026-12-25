# ASIC: energy on SkyWater 130 nm with open-source tools

This flow takes `../rtl/mac8.v` from Verilog to a layout on sky130 and computes its energy per MAC. It uses [IIC-OSIC-TOOLS](https://github.com/iic-jku/IIC-OSIC-TOOLS) from JKU, a container with LibreLane, OpenROAD, OpenSTA, Icarus Verilog and the sky130 PDK.

## Set up

You need Docker or Podman. The image is about 4 GB to download and 12 GB on disk.

```bash
cd Hardware
docker run --rm --user 0 -v "$PWD":/work -w /work --entrypoint bash \
  hpretl/iic-osic-tools:2026.12 -lc "bash ASIC/run.sh"
```

Keep the image tag fixed: a different tool version gives a different layout and a different energy.

## What the script does

1. LibreLane synthesizes, places and routes the design, runs DRC and LVS, and extracts the wire parasitics.
2. Icarus Verilog simulates the final netlist with 10,000 random input pairs and checks every result, once without delays and once with the extracted delays, which adds glitches.
3. OpenSTA combines the activity with the parasitics and the cell library. The result goes to `energy.txt`.

Run it with `SKIP_PNR=1` to reuse the last layout.

## Expected result

```text
tool default activity       1058.7 uW  21.17 pJ/MAC
simulated, no glitches       586.1 uW  11.72 pJ/MAC
simulated, with glitches     886.8 uW  17.74 pJ/MAC
```

Use the last line. The layout is the same in all three cases, so the spread comes only from the assumed signal activity.

## Limits

- Conditions: typical corner, 25 °C, 1.8 V, 50 MHz. This is a post-layout simulation, not measured silicon.
- The number covers logic only, without SRAM or IO.
- The OpenRAM macros in the PDK list the same power for read, write and idle, so do not use their `.lib` files for energy. Characterize them with SPICE first.
- In the simulation with delays, flip-flops use a fixed 0.3 ns delay because Icarus does not support their timing model (`make_timing_lib.py`).
