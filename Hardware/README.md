# Hardware: the same calculation on different chips

A language model spends most of its work on one small step: multiply two numbers, then add the result to a running total. Engineers call this step a **MAC** (multiply-accumulate). The nanoGPT model in this repository needs about 217,000 MACs to process one character.

This folder shows how much energy one MAC takes on different kinds of chips. Everything runs on a normal computer with free tools. You do not need to buy a board, and you do not need to know anything about chips.

| Folder | Kind of chip | In one sentence | State |
|---|---|---|---|
| [`FPGA/`](FPGA/README.md) | FPGA | A chip full of small blocks that you can rewire as often as you like | Ready |
| [`ASIC/`](ASIC/README.md) | ASIC | A chip built for one job, which can never be changed | Ready |
| [`GPU/`](GPU/README.md) | GPU | The graphics card that most people use for AI | Energy measurement planned |
| [`CIM/`](CIM/README.md) | Compute-in-memory | A memory that does the calculation itself | Planned |
| `rtl/` | | The circuit that the FPGA and ASIC chapters share | Ready |
| [`rtl/nanolpu/`](rtl/nanolpu/README.md) | | nanoLPU, a complete chip that runs the whole model and writes text | Works in simulation, not yet drawn as a chip |
| `weights/` | | The trained model: one text file with 8-bit numbers, for all chips | Ready |
| `reference/` | | The same model in plain Python, to compare the chips with | Ready |

Do the four steps below once. Then read the FPGA chapter, and after it the ASIC chapter.

## Step 1: Get a Linux terminal

Most free chip design tools are written for Linux. We tested everything on Ubuntu 24.04, a widely used free version of Linux.

**Windows 10 or 11.** Windows can run Ubuntu in a window. The feature is called [WSL](https://learn.microsoft.com/windows/wsl/install) and comes from Microsoft.

1. Right-click the Start button and choose **Terminal (Admin)** or **PowerShell (Admin)**.
2. Type this line and press Enter:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

3. Restart the computer if Windows asks you to.
4. Open **Ubuntu 24.04** from the Start menu. The first time, it asks you to choose a user name and a password. Nothing appears on the screen while you type the password. That is normal.

**Ubuntu.** Open the Terminal app.

**macOS.** Open the Terminal app. Skip the two `sudo apt` lines in Step 2 and all of Step 3, and choose the Docker option in each chapter. We have not tested this on a Mac yet.

Type all the commands below into this terminal.

## Step 2: Download this repository

```bash
sudo apt update
sudo apt install -y git iverilog
git clone -b fnt-tutorial https://github.com/ruhai-lin/Efficient_nanoGPT.git ~/Efficient_nanoGPT
```

- `sudo` runs a command as the administrator. It asks for the password that you chose in Step 1.
- `apt` is Ubuntu's app store for the terminal. Here it installs `git`, which downloads projects, and `iverilog`, which simulates circuits.
- `git clone` copies this repository into the folder `Efficient_nanoGPT` in your home folder. The sign `~` is short for your home folder.

Now let the model write something:

```bash
cd ~/Efficient_nanoGPT
python3 Hardware/reference/nanogpt_int8.py
```

It prints 300 characters in the style of Shakespeare, about 40 per second. The model is tiny, so expect the look of a play and many invented words:

```text
GLOUCESBY:
The you have to other news
With I drts heavy that would been lives.
```

This program calculates with whole numbers only, like the chips in this folder. It loads the trained model from `weights/nanogpt_int8.hex`. You can open that file in a text editor: each line holds 16 numbers of 8 bits, and the comments say which part of the model they belong to. With the same start and the same `--seed`, every chip has to print exactly the same text. That is how we check that a circuit is correct.

## Step 3: Test the circuit

The file `rtl/mac8.v` describes our MAC circuit in **Verilog**, a language for describing circuits. The file `rtl/mac8_tb.v` is its exam: it sends 10,000 random pairs of numbers into the circuit and checks every answer.

```bash
cd ~/Efficient_nanoGPT/Hardware/rtl
iverilog -g2012 -o mac8.vvp mac8.v mac8_tb.v
vvp mac8.vvp
```

The second line turns the circuit and its exam into a simulation, and the third line runs it. You should see this:

```text
MACs=10000 errors=0
```

The simulator is [Icarus Verilog](https://github.com/steveicarus/iverilog), a free program started by Stephen Williams.

## Step 4: Install Docker

The ASIC chapter needs Docker. In the FPGA chapter you can choose.

**What it is.** Docker runs programs inside a *container*, a sealed box with its own small Linux system. A container is made from an *image*, a file in which somebody has already installed all the tools in the right versions. You download the image once. The programs in the box do not change the settings of your computer, and when you delete the image, the tools are gone.

**How to install it.**

- **Windows:** Install [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the default options and start it. Open **Settings > Resources > WSL integration** and switch on `Ubuntu-24.04`. After that, the `docker` command works in your Ubuntu window.
- **macOS:** Install [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/) and start it.
- **Ubuntu:** Type the two lines below, then log out and log in again. The second line lets you use Docker without `sudo`. Anyone who can use Docker can control the whole computer, so do this only on your own machine.

  ```bash
  sudo apt install -y docker.io
  sudo usermod -aG docker $USER
  ```

**Check it.** This command should print `Hello from Docker!`:

```bash
docker run --rm hello-world
```

**How to read a Docker command.** The chapters use commands of this form:

```text
docker run --rm -v "$PWD":/work -w /work IMAGE COMMAND
```

| Part | Meaning |
|---|---|
| `docker run` | Make a container and start it |
| `--rm` | Throw the container away when it is done. The image stays. |
| `-v "$PWD":/work` | Share the current folder with the container, where it is called `/work`. Files that the container saves there stay on your computer. |
| `-w /work` | Start in that folder |
| `IMAGE` | The image to use. The part after the colon is its version. |
| `COMMAND` | The program to run inside the container |

## How to read the numbers

- **pJ (picojoule)** is a unit of energy. Lifting an apple by one metre takes about one joule. A picojoule is a million times a million times smaller.
- **130 nm** describes how small the parts on a chip are. A human hair is about 600 times wider. Modern chips are much smaller than 130 nm. We use this older size because one factory has published all the data that you need to design for it.
- All FPGA and ASIC numbers come from simulation. Nobody has measured them on a real chip.
