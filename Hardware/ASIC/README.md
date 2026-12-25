# ASIC: design your own small chip

An ASIC is a chip that is made for one job. Nothing on it can be rewired, so signals take short paths and little energy is wasted. The downside is that nobody can repair a mistake after the factory has made the chip. Designers therefore check everything on a computer first.

In this chapter you do the same. You turn our Verilog circuit into the drawing that a chip factory works from, check it, and calculate its energy. Nothing is sent to a factory.

Before you start, do all four steps in [`../README.md`](../README.md), including Docker.

![Layout of the finished MAC circuit](layout.png)

*The result of this chapter: a circuit about 0.12 mm wide, slightly wider than a human hair. The logic gates sit in the horizontal rows. The pink and blue lines are metal wires.*

## The tools and where they come from

**The factory data.** To design a chip, you need the rules of the factory and its library of ready-made logic gates. This package is called a PDK. Most PDKs are secret. In 2020, Google and the American chip factory SkyWater published the PDK for SkyWater's 130 nm process. It is called [sky130](https://github.com/google/skywater-pdk), and everybody may use it.

**The programs.** We use [IIC-OSIC-TOOLS](https://github.com/iic-jku/IIC-OSIC-TOOLS), a Docker image from a chip design group at Johannes Kepler University (JKU) in Linz, Austria. It contains sky130 and dozens of free design tools. Installing them one by one would take days, so this chapter has no option without Docker. These are the tools that we use:

| Tool | Its job |
|---|---|
| [LibreLane](https://github.com/librelane/librelane) | Starts the other tools in the right order |
| [Yosys](https://github.com/YosysHQ/yosys) | Translates the Verilog circuit into logic gates from sky130 |
| [OpenROAD](https://github.com/The-OpenROAD-Project/OpenROAD) | Places the gates on the chip and draws the wires |
| [Magic](https://github.com/RTimothyEdwards/magic) and [KLayout](https://www.klayout.de) | Check that the drawing follows the rules of the factory |
| [Netgen](https://github.com/RTimothyEdwards/netgen) | Checks that the drawing is still the same circuit |
| [Icarus Verilog](https://github.com/steveicarus/iverilog) | Simulates the finished chip |
| [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) | Calculates speed and power |

## Download the tools

The download is about 4 GB. Keep 20 GB of disk space free, because Docker unpacks it.

```bash
docker pull hpretl/iic-osic-tools:2026.12
```

`hpretl/iic-osic-tools` is the name of the image, and `2026.12` is the version that we tested. Please use this version. A different one draws a slightly different chip and gives different numbers.

## Make the chip

```bash
cd ~/Efficient_nanoGPT/Hardware
docker run --rm --user 0 -v "$PWD":/work -w /work --entrypoint bash \
  hpretl/iic-osic-tools:2026.12 -lc "bash ASIC/run.sh"
```

Step 4 in [`../README.md`](../README.md) explains most parts of this command. Two parts are new. `--user 0` makes you the administrator inside the container. `--entrypoint bash` with `-lc` starts a plain terminal instead of the desktop that this image normally opens.

The script takes about 3 minutes on our server. A laptop needs longer. The first lines start with `[INFO]` and come from the image itself. You can ignore them.

## What you should see

```text
tool default activity       1058.7 uW  21.17 pJ/MAC
simulated, no glitches       586.1 uW  11.72 pJ/MAC
simulated, with glitches     886.8 uW  17.74 pJ/MAC
```

The chip is the same in all three lines. They differ in how often we think its signals change. In the first line, the tool guesses. In the second line, we count the changes in a simulation. In the third line, the simulation also knows how long each signal takes to arrive, so it includes the short extra flips called *glitches*. The third line is the most realistic one, so use **17.7 pJ per MAC**.

**Look at your chip.** The picture is in `ASIC/runs/asic/final/render/mac8.png`. On Windows, this opens the folder:

```bash
cd ASIC/runs/asic/final/render && explorer.exe .
```

To zoom in on every wire, install [KLayout](https://www.klayout.de/build.html) on your computer and open the file `mac8.gds` from the folder `ASIC/runs/asic/final/gds`. This is the kind of file that a factory receives.

## What the script did

1. LibreLane ran the design tools, from Verilog to the finished drawing, and checked it against the factory's rules.
2. Icarus Verilog simulated the finished chip with 10,000 random pairs of numbers and checked every answer.
3. OpenSTA combined the signal changes with the size of the gates and the length of the wires, and calculated the power.
4. The script divided the power by the number of MACs per second. The result is also saved in `ASIC/energy.txt`.

If you only want to repeat steps 2 to 4, write `SKIP_PNR=1 bash ASIC/run.sh` inside the quotation marks.

## If something goes wrong

| Message | What to do |
|---|---|
| `docker: command not found` or `Cannot connect to the Docker daemon` | Start Docker Desktop, and check the WSL integration in Step 4 of `../README.md`. |
| `permission denied` with `docker.sock` | On Ubuntu, log out and log in again after the `usermod` command. |
| `no space left on device` | Free some disk space. `docker system prune` removes containers and images that you no longer use. |

To remove the tools, type `docker rmi hpretl/iic-osic-tools:2026.12`.

## How far you can trust the numbers

- This is a simulation of the finished drawing at 25 °C, 1.8 V and 50 MHz. Nobody has measured a real chip.
- The number covers the logic only. Memory and the connections to the outside world are not included.
- sky130 also comes with memory blocks made by OpenRAM. Their data files list the same power for reading, writing and waiting, so do not use them to calculate energy.
- In the third simulation, the flip-flops have a fixed delay of 0.3 ns, because Icarus Verilog does not support their exact timing model (see `make_timing_lib.py`).
