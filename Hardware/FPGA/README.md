# FPGA: one multiplication on a chip that you can rewire

An FPGA is a chip full of small general-purpose blocks, with wires and switches between them. The switches decide which circuit the chip becomes, and you can change it again tomorrow. This freedom costs energy, because every signal has to pass through many switches. In this chapter you find out how much.

You do not need a real FPGA. We use a computer model of a 130 nm FPGA.

Before you start, do Steps 1 to 3 in [`../README.md`](../README.md).

## The tools and where they come from

| Tool | What it does here | Who makes it |
|---|---|---|
| [VTR](https://verilogtorouting.org) (Verilog to Routing) | Fits our circuit onto the FPGA model and estimates the power | A free research project led by the University of Toronto, with contributors from all over the world |
| [Icarus Verilog](https://github.com/steveicarus/iverilog) | Simulates the finished circuit | A free simulator started by Stephen Williams |
| PTM 130 nm | Describes how transistors of this size behave | The Predictive Technology Model from Arizona State University. It is included in VTR. |

FPGA companies have their own programs, such as Vivado from AMD. We do not use Vivado, because it only works for AMD's own chips of 28 nm and smaller, and here we want to compare chips at 130 nm.

## Install VTR

You need about 5 GB of free disk space and 8 GB of memory. Choose one of the two options. Both do the same steps.

### Option A: Install it yourself

**1. Install the helper programs.** VTR comes as source code, so your computer first has to *compile* it, which means turning it into a program that can run. This command installs the compiler and the other parts that VTR needs.

```bash
sudo apt install -y git wget time build-essential cmake bison flex pkg-config gawk \
  python3-dev python3-venv libtbb-dev libreadline-dev tcl-dev libffi-dev zlib1g-dev
```

**2. Download VTR** into the folder `vtr` in your home folder.

```bash
git clone --depth 1 --branch v9.0.0 --recurse-submodules --shallow-submodules \
  https://github.com/verilog-to-routing/vtr-verilog-to-routing.git ~/vtr
```

`--branch v9.0.0` picks the version that we tested. `--recurse-submodules` also downloads the other projects that VTR is built from. The two options with `depth` and `shallow` skip old versions, so the download is smaller.

**3. Add the Python packages.** Some parts of VTR are Python scripts. The second line makes a private Python folder called `.venv` inside `~/vtr`, so your normal Python stays as it is.

```bash
cd ~/vtr
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**4. Compile VTR.** This is the slow part. Plan 10 to 30 minutes.

```bash
PATH="$PWD/.venv/bin:$PATH" make -j4 CMAKE_PARAMS="-DVPR_USE_EZGL=off"
```

- `PATH=...` tells this one command to use the private Python. It does not change your settings.
- `-j4` compiles four files at the same time. If your computer has little memory, use `-j2`.
- `-DVPR_USE_EZGL=off` leaves out VTR's graphical window, which we do not need.

**5. Run the experiment.** `VTR_ROOT=~/vtr` tells the script where you installed VTR.

```bash
cd ~/Efficient_nanoGPT/Hardware
VTR_ROOT=~/vtr bash FPGA/run.sh
```

### Option B: Let Docker install it

Do Step 4 in [`../README.md`](../README.md) first. Then type:

```bash
cd ~/Efficient_nanoGPT/Hardware
docker build -t vtr130:9.0.0 FPGA
docker run --rm -v "$PWD":/work vtr130:9.0.0 bash FPGA/run.sh
```

`docker build` reads the file [`FPGA/Dockerfile`](Dockerfile), a list of the same steps as in Option A, and saves the result as an image with the name `vtr130:9.0.0`. The last line runs the experiment in that image.

## What you should see

The script takes a few seconds and ends with these lines:

```text
VTR default activity       dynamic  51.96 + static 101.20 = 153.16 pJ/MAC   (max 117 MHz)
simulated, no glitches     dynamic  95.11 + static 100.61 = 195.72 pJ/MAC   (max 117 MHz)
simulated, with glitches   dynamic 119.38 + static 100.62 = 220.00 pJ/MAC   (max 117 MHz)
```

- **Dynamic** energy is used when signals change. **Static** energy leaks away all the time, even when nothing changes, like water from a dripping tap.
- The circuit is the same in all three lines. They differ in how often we think its signals change. In the first line, VTR guesses. In the second line, we count the changes in a simulation. In the third line, the simulation also knows how long each signal takes to arrive. Signals then arrive at slightly different moments, and some outputs flip back and forth before they settle. These extra flips are called *glitches*.
- The third line is the most realistic one, so use **220 pJ per MAC**. The same circuit takes about 17.7 pJ in the [ASIC chapter](../ASIC/README.md).

## What the script did

1. VTR translated `../rtl/mac8.v` into blocks that exist on the FPGA, chose a place for each block, and connected them with wires.
2. Icarus Verilog simulated the result with 10,000 random pairs of numbers and checked every answer. `activity.py` counted how often each signal changed.
3. VTR used these counts to calculate the power again.
4. The script divided the power by the number of MACs per second. The result is also saved in `FPGA/energy.txt`.

## If something goes wrong

| Message | What to do |
|---|---|
| `Killed` or `fatal error` while compiling | The computer ran out of memory. Run the `make` line again with `-j1`. It continues where it stopped. |
| `VTR not found` | Check that `VTR_ROOT` names the folder from step 2. |
| `iverilog: command not found` | Run `sudo apt install -y iverilog`. |
| `docker: command not found` or `Cannot connect to the Docker daemon` | Start Docker Desktop, and check the WSL integration in Step 4 of `../README.md`. |

To remove everything, delete the folder with `rm -rf ~/vtr`, or the image with `docker rmi vtr130:9.0.0`.

## How far you can trust the numbers

- The FPGA is an academic model (130 nm PTM transistors, 1.3 V, 85 °C). You cannot buy this chip.
- The static energy covers the whole FPGA, a grid of 8 by 8 blocks. Our small circuit leaves most of it empty, so the static part looks large.
- VTR reports power at the highest clock speed. The script converts the static part to 50 MHz, the clock of the ASIC chapter.
- The multiplier blocks in this model cannot handle negative numbers. `mac8.v` adds a small correction for them, only in the FPGA version.
