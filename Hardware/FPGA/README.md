# FPGA: energy at 130 nm with open-source tools

This flow estimates the energy of a design on a generic 130 nm FPGA with [VTR](https://verilogtorouting.org/). You do not need Vivado or a board. The example design is one 8-bit multiply-accumulate (MAC) unit, `../rtl/mac8.v`, which the ASIC flow also uses.

## Set up

You need Docker or Podman. The image clones and compiles VTR 9.0.0 (about 4 GB).

```bash
cd Hardware
docker build --build-arg JOBS=8 -t vtr130:9.0.0 FPGA
docker run --rm -v "$PWD":/work vtr130:9.0.0 bash FPGA/run.sh
```

On a shared server with rootless Podman and no subordinate user ids, add `--storage-opt overlay.ignore_chown_errors=true` after `podman`.

## What the script does

1. VTR synthesizes, places and routes the design, then reports power with an *assumed* signal activity.
2. Icarus Verilog simulates the routed netlist with 10,000 random input pairs and checks every result. `activity.py` turns the waveform into measured activity for each net.
3. VTR computes power again with the measured activity. The script does this twice, without delays and with the routed delays (`delays.py`), which adds glitches.
4. The result goes to `energy.txt`.

VTR reports power at the highest clock the design can reach. Dynamic energy per MAC does not depend on the clock, but static energy does, so the script converts static power to the 50 MHz clock of the ASIC flow.

## Expected result

```text
VTR default activity       dynamic  51.96 + static 101.20 = 153.16 pJ/MAC   (max 117 MHz)
simulated, no glitches     dynamic  95.11 + static 100.61 = 195.72 pJ/MAC   (max 117 MHz)
simulated, with glitches   dynamic 119.38 + static 100.62 = 220.00 pJ/MAC   (max 117 MHz)
```

Use the last line. The same MAC on sky130 takes 17.7 pJ (see `../ASIC`).

## Limits

- The FPGA is a generic academic model (130 nm PTM transistors, 1.3 V, 85 °C), not a commercial device.
- Static energy covers the whole 8 × 8 FPGA grid, most of which this small design leaves empty.
- The hard multiplier is unsigned. `mac8.v` corrects the result for negative operands in the FPGA version only.
- This is a model, not a measurement.
