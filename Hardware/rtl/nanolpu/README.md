# nanoLPU: a chip that writes

nanoLPU is a chip that can do only one thing: run the nanoGPT model of this repository. You give it a character, and it answers with the next one. All 210,000 weights are stored on the chip itself, so nothing has to be fetched from an external memory. Real language processors such as the LPU from Groq follow the same idea on a much larger scale.

| File | What it is |
|---|---|
| `nanolpu.v` | The chip, about 340 lines of Verilog |
| `tables.v` | Two small tables, for Softmax and for the random choice of characters. `make_tables.py` writes them. |
| `memories.v` | The memory. A factory replaces it with its own memory blocks. |
| `nanolpu_tb.v` | The outside world: it loads the weights, sends the first character and prints the answers. |

## Let it write

Simulating a whole chip is a lot of work, so we use [Verilator](https://www.veripool.org/verilator/), a free simulator that first turns the circuit into a fast C++ program. In your Ubuntu window:

```bash
sudo apt install -y verilator g++ make
cd ~/Efficient_nanoGPT/Hardware/rtl/nanolpu
verilator --binary -O3 --top-module nanolpu_tb -o nanolpu nanolpu_tb.v nanolpu.v memories.v tables.v
./obj_dir/nanolpu +chars=300
```

The third line needs about half a minute. The last line starts the chip, and the text appears character by character:

```text
GLOUCESBY:
The you have to other news
With I drts heavy that would been lives.
```

You can also give it a beginning and change the dice. Write `_` for a space:

```bash
./obj_dir/nanolpu +chars=300 +seed=7 +prompt=To_be,_or_not_to_be
```

Is the circuit correct? This script lets the chip and the Python program from `../../reference` write the same five texts and compares every character:

```bash
bash check.sh
```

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

One character takes about 17,700 clock cycles. At 50 MHz, that would be 2,800 characters per second.
