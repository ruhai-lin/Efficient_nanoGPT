#!/usr/bin/env python3
"""nanoGPT with integers only, one character at a time.

This is the answer sheet for every chip in the Hardware folder: they load the same
weight file, do the same arithmetic, and must print the same characters.
It needs Python 3 and nothing else.

    python3 Hardware/reference/nanogpt_int8.py
    python3 Hardware/reference/nanogpt_int8.py --prompt "ROMEO:" --chars 500 --seed 7
"""
import argparse, math, os, sys, time

DIM, HEADS, LAYERS, CONTEXT = 64, 4, 4, 32      # the size of our nanoGPT
HEAD = DIM // HEADS                             # 16 numbers per attention head
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'weights', 'nanogpt_int8.hex')

# ---------------------------------------------------------------- small integer tools
def scale(a, m, s):
    """Multiply by the fraction m / 2^s and round. This is how a chip multiplies by 0.0123."""
    return (a * m + (1 << (s - 1))) >> s

def clip(a, low, high):
    return low if a < low else high if a > high else a

# Two functions that are hard to compute but easy to look up in a table of 256 entries.
EXP    = [round(127 * math.exp(-i / 32)) for i in range(256)]                         # e^(-x), x in steps of 1/32
GUMBEL = [round(-32 * math.log(-math.log((i + 0.5) / 256))) for i in range(256)]      # random numbers for sampling

# ---------------------------------------------------------------- the weight file
class Reader:
    """The file is a list of 128-bit words, 16 bytes each, in the order the chip reads them."""
    def __init__(self, path):
        self.words, self.chars = [], None
        for line in open(path, encoding='ascii'):
            if line.startswith('// characters: '):
                self.chars = bytes.fromhex(line.split()[-1]).decode()
            line = line.split('//')[0].strip()
            if line:
                self.words.append(bytes.fromhex(line)[::-1])        # the last two digits are byte 0
        self.at = 0
    def raw(self, words):
        self.at += words
        return b''.join(self.words[self.at - words:self.at])
    def ints(self, words, size):                                    # size: bytes per number
        b = self.raw(words)
        return [int.from_bytes(b[i:i + size], 'little', signed=True) for i in range(0, len(b), size)]
    def constants(self, words):                                     # pairs (m, s) for scale()
        b = self.raw(words)
        return [(int.from_bytes(b[i:i + 2], 'little'), b[i + 2], int.from_bytes(b[i:i + 4], 'little')) for i in range(0, len(b), 4)]
    def norm(self):
        v = self.ints(DIM // 4, 2)
        return v[0::2], v[1::2]                                     # gain and offset of each channel
    def matrix(self, rows, cols, bias):
        w, b = [], []
        for r in range(0, rows, 8):                                 # 8 biases, then the 8 rows they belong to
            n = min(8, rows - r)
            b += self.ints(1, 2)[:n] if bias else [0] * n
            for _ in range(n):
                w.append(self.ints(cols // 16, 1))
        return w, b

class Layer:
    def __init__(self, f):
        c = f.constants(2)
        (self.mq, self.mk, self.mv, self.msoft), self.attn = [x[:2] for x in c[:4]], c[4][2]
        self.mproj, self.mfc1, self.mfc2 = [x[:2] for x in c[5:8]]
        self.norm1 = f.norm()
        self.q, self.k, self.v = [f.matrix(DIM, DIM, bias=False) for _ in range(3)]
        self.proj  = f.matrix(DIM, DIM, bias=True)
        self.norm2 = f.norm()
        self.fc1   = f.matrix(4 * DIM, DIM, bias=True)
        self.fc2   = f.matrix(DIM, 4 * DIM, bias=True)

# ---------------------------------------------------------------- the model
def matvec(matrix, x):
    """The one operation that matters: multiply and add. 200,768 times per character."""
    return [sum(map(int.__mul__, row, x)) + b for row, b in zip(*matrix)]

def layer_norm(x, gain_offset):
    """Shift to mean 0, stretch to standard deviation 1, then apply the learned gain and offset."""
    mean = (sum(x) + DIM // 2) // DIM
    d    = [a - mean for a in x]
    root = max(1, math.isqrt(sum(a * a for a in d)))                # 8 x the standard deviation
    inv  = min((1 << 28) // root, 65535)                            # one division instead of 64
    out  = []
    for a, gain, offset in zip(d, *gain_offset):
        n = scale(a, inv, 15)                                       # 1024 means one standard deviation
        out.append(clip((n * gain + (offset << 10) + (1 << 17)) >> 18, -127, 127))
    return out

class NanoGPT:
    def __init__(self, path=WEIGHTS):
        f = Reader(path)
        self.chars  = f.chars
        self.tok    = [f.ints(DIM // 16, 1) for _ in self.chars]
        self.pos    = [f.ints(DIM // 16, 1) for _ in range(CONTEXT)]
        self.layers = [Layer(f) for _ in range(LAYERS)]
        self.mhead  = f.constants(1)[0][:2]
        self.normf  = f.norm()
        self.head   = f.matrix(len(self.chars), DIM, bias=True)
        # The chip remembers the K and V vectors of earlier characters (the "KV cache").
        self.kcache = [[None] * CONTEXT for _ in range(LAYERS)]
        self.vcache = [[None] * CONTEXT for _ in range(LAYERS)]
        self.rng    = 1

    def logits(self, token, pos):
        """Read one character at one position and score every possible next character."""
        x = [(a + b) << 5 for a, b in zip(self.tok[token], self.pos[pos])]        # 1024 means 1.0
        for i, L in enumerate(self.layers):
            # --- attention: which earlier characters matter now?
            z = layer_norm(x, L.norm1)
            q                   = [clip(scale(a, *L.mq), -127, 127) for a in matvec(L.q, z)]
            self.kcache[i][pos] = [clip(scale(a, *L.mk), -127, 127) for a in matvec(L.k, z)]
            self.vcache[i][pos] = [clip(scale(a, *L.mv), -127, 127) for a in matvec(L.v, z)]
            out = []
            for h in range(0, DIM, HEAD):
                score = [sum(map(int.__mul__, q[h:h + HEAD], self.kcache[i][t][h:h + HEAD])) for t in range(pos + 1)]
                best  = max(score)
                p     = [EXP[min(255, scale(best - s, *L.msoft))] for s in score]  # Softmax without the division ...
                inv   = L.attn // sum(p)                                           # ... which we do once, here
                for d in range(h, h + HEAD):
                    acc = sum(p[t] * self.vcache[i][t][d] for t in range(pos + 1))
                    out.append(clip(scale(acc, inv, 22), -127, 127))
            x = [clip(a + scale(b, *L.mproj), -32768, 32767) for a, b in zip(x, matvec(L.proj, out))]
            # --- feed-forward: think about what attention found
            z = layer_norm(x, L.norm2)
            h = [clip(scale(a, *L.mfc1), 0, 127) for a in matvec(L.fc1, z)]        # the lower limit 0 is the ReLU
            x = [clip(a + scale(b, *L.mfc2), -32768, 32767) for a, b in zip(x, matvec(L.fc2, h))]
        return matvec(self.head, layer_norm(x, self.normf))

    def step(self, token, pos):
        """Read one character and choose the next one."""
        best, choice = None, None
        for i, a in enumerate(self.logits(token, pos)):
            r = self.rng                                            # a tiny random number generator (xorshift32)
            r ^= (r << 13) & 0xFFFFFFFF; r ^= r >> 17; r ^= (r << 5) & 0xFFFFFFFF
            self.rng = r
            score = scale(a, *self.mhead) + GUMBEL[r >> 24]         # add luck to every score, then take the best
            if best is None or score > best:
                best, choice = score, i
        return choice

def generate(model, prompt, chars, seed):
    """Print text. The model sees 32 characters; when they are used up, keep the last 16 and go on."""
    model.rng = seed
    text, pos = [model.chars.index(c) for c in prompt], 0
    for t in text[:-1]:
        model.step(t, pos); pos += 1
    while chars:
        if pos == CONTEXT:
            for pos, t in enumerate(text[-CONTEXT // 2:-1]):
                model.step(t, pos)
            pos += 1
        text.append(model.step(text[-1], pos)); pos += 1; chars -= 1
        yield model.chars[text[-1]]

if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--weights', default=WEIGHTS); a.add_argument('--prompt', default='\n')
    a.add_argument('--chars', type=int, default=300); a.add_argument('--seed', type=int, default=1)
    a = a.parse_args()
    model, start = NanoGPT(a.weights), time.time()
    print(a.prompt.lstrip('\n'), end='')
    for c in generate(model, a.prompt[-CONTEXT:], a.chars, a.seed):
        print(c, end='', flush=True)
    print()
    print('\n[%d characters, %.0f per second]' % (a.chars, a.chars / (time.time() - start)), file=sys.stderr)
