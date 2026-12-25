#!/usr/bin/env bash
# Lets nanoLPU and the Python program write the same five texts and compares them character by character.
set -e
cd "$(dirname "$0")"
verilator --binary -O3 --build-jobs 4 --timescale 1ns/1ps --top-module nanolpu_tb -o nanolpu *.v > build.log
check() {                                   # check SEED PROMPT
    ./obj_dir/nanolpu +chars=500 +seed=$1 +prompt="${2// /_}" 2> /dev/null > chip_$1.txt
    python3 ../../reference/nanogpt_int8.py --chars 500 --seed $1 --prompt "$2" 2> /dev/null > python_$1.txt
    n=$(wc -c < python_$1.txt)              # the simulator adds a line of its own after the text
    if cmp -n $n chip_$1.txt python_$1.txt; then echo "seed $1: same text, $n characters"; else echo "seed $1: DIFFERENT"; fi
}
check 1 "ROMEO:" & check 2 "JULIET:" & check 3 "To be, or not to be, that is it:" & check 4 "KING" & check 5 "A" & wait
./obj_dir/nanolpu +chars=1 +test | grep "memory test"
