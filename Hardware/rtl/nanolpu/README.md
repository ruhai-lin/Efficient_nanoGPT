# nanoLPU: a chip that writes

nanoLPU is a chip that can do only one thing: run the nanoGPT model of this repository. You connect it to a computer with a serial cable, type the beginning of a text and press Enter. The chip continues the text until you press another key.

All 210,000 weights of the model are stored on the chip itself, so nothing has to be fetched from an external memory. Real language processors, such as the LPU from Groq, follow the same idea on a much larger scale.

Nobody has built nanoLPU yet. For now, it lives in a simulator.

## Let it write

Simulating a whole chip is a lot of work, so we use [Verilator](https://www.veripool.org/verilator/), a free simulator that first turns the circuit into a fast C++ program. In your Ubuntu window:

```bash
sudo apt install -y verilator g++ make
cd ~/Efficient_nanoGPT/Hardware/rtl/nanolpu
verilator --binary -O3 --timescale 1ns/1ps --top-module nanolpu_tb -o nanolpu *.v
./obj_dir/nanolpu +chars=300
```

The third line needs about half a minute. The last line starts the chip. First the weights travel through the cable, which takes some seconds. Then the text appears character by character:

```text
GLOUCESBY:
The you have to other news
With I drts heavy that would been lives.
```

You can also choose the beginning and another start value for the random numbers. Write `_` for a space:

```bash
./obj_dir/nanolpu +chars=300 +seed=7 +prompt=To_be,_or_not_to_be
```

Is the circuit correct? This script lets the chip and the Python program from `../../reference` write the same five texts and compares every character. It also reads all the weights back from the chip:

```bash
bash check.sh
```

## The files

| File | What it is |
|---|---|
| `nanolpu_chip.v` | The complete chip: the serial port, the last 32 characters, and the two parts below |
| `nanolpu.v` | The part that calculates |
| `memory.v` | The memory, made of 7 equal blocks with 32 KB each |
| `ram.v` | One such block for the simulator. A real chip uses a block that was drawn for its factory. |
| `tables.v` | Two small tables, for Softmax and for the random choice of characters. `make_tables.py` writes them. |
| `nanolpu_tb.v` | The computer at the other end of the cable |

## How it works

A language model is mostly one thing: long rows of numbers that are multiplied in pairs and added up. nanoLPU has a row of 16 MACs, so it handles 16 pairs in every clock cycle. All other parts exist to keep this row busy.

```text
 weight memory ----> 16 weights --\
                                   16 MACs --> running total --> scaler --> results
 work memory ------> 16 inputs ---/                                            |
      ^                                                                        |
      '------------------------------------------------------------------------'
```

- **The weight memory** holds the numbers in the order in which the chip needs them. To find the next weights, the chip only counts: 0, 1, 2, and so on.
- **The scaler** brings a large total back to 8 bits, so that it can be the input of the next step. Its multiplier also does the odd jobs of LayerNorm and Softmax.
- **The key/value memory** remembers the earlier characters, so that the chip does not calculate them again.
- **The control** walks through a list of steps: normalize, attention, normalize, feed-forward, four times, and then a score for each of the 65 characters. It adds a random number to each score and picks the highest.

Reading one character and choosing the next takes about 17,700 clock cycles. The clock of our chip ticks 10 million times per second (10 MHz), so that is 1.8 milliseconds. The model can look at 32 characters. When they are used up, the chip keeps the last 16, reads them again and goes on, so in the long run it writes about 280 characters per second. That is far more than you can read.
