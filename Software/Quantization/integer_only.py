# ============================================
# integer_only.py: from "INT8 weights" to "integers only"
# Quantization.py turns the Linear layers into INT8 but keeps FP32 in between: LayerNorm,
# Softmax, the embeddings and every scale factor. A small chip has no FP32 unit.
# Here the rest becomes integer arithmetic too, and everything is written into one text
# file, nanogpt_int8.hex, that every Hardware chapter loads.
# ============================================
import math
import torch

# -------------------------------
# Number formats (the chips rely on these)
# -------------------------------
#   weights, embeddings, activations : 8 bits,  -127 ... 127
#   residual stream x                : 16 bits, 1024 means 1.0  (so -32 ... 32 fits)
#   biases, LayerNorm gain, offset   : 16 bits
#   a real scale factor r            : m / 2^s with a 16-bit integer m
RESIDUAL = 1024
EMBED    = 32          # an embedding value of 32 means 1.0
EXP_STEP = 32          # the exp() table has 32 entries per unit
TEMPERATURE = 0.8      # below 1: safer text. The chip adds luck to the scores, see nanogpt_int8.py


def fraction(r):
    """Real factor r -> (m, s) with r = m / 2^s and m between 32768 and 65535."""
    r = float(r)
    s = 15 - math.floor(math.log2(r))
    m = round(r * 2 ** s)
    return (m, s) if m < 65536 else (m // 2, s - 1)


def to_int(x, limit):
    return torch.clamp(torch.round(x), -limit, limit).to(torch.int64)


@torch.no_grad()
def calibrate(model, batches):
    """Run some text through the FP32 model and remember the largest value at each point."""
    peak, hooks = {}, []
    def watch(module, key, side, per_channel=False):
        def hook(mod, inp, out):
            v = (inp[0] if side == 'in' else out).detach().abs().reshape(-1, (inp[0] if side == 'in' else out).shape[-1])
            v = v.amax(0) if per_channel else v.amax()
            peak[key] = torch.maximum(peak[key], v) if key in peak else v
        hooks.append(module.register_forward_hook(hook))
    for l, block in enumerate(model.blocks):
        watch(block.ln1, f'{l}.z1', 'out', per_channel=True)
        watch(block.ln2, f'{l}.z2', 'out', per_channel=True)
        for head in block.sa.heads:
            watch(head.query, f'{l}.q', 'out'); watch(head.key, f'{l}.k', 'out'); watch(head.value, f'{l}.v', 'out')
        watch(block.sa.proj, f'{l}.o', 'in')
        watch(block.ffwd.net[2], f'{l}.h', 'in')
    watch(model.ln_f, 'zf', 'out', per_channel=True)
    model.eval()
    for idx in batches:
        model(idx)
    for h in hooks:
        h.remove()
    return {k: v.cpu().double() for k, v in peak.items()}


class HexFile:
    """Collects 128-bit words. One line of the file is one word, byte 0 on the right."""
    def __init__(self):
        self.lines, self.words = [], 0
    def note(self, text):
        self.lines.append(f'// {text}')
    def put(self, values, size):                     # size: bytes per number
        b = b''.join(int(v).to_bytes(size, 'little', signed=True) for v in values)
        b += bytes(-len(b) % 16)
        for i in range(0, len(b), 16):
            self.lines.append(b[i:i + 16][::-1].hex()); self.words += 1


@torch.no_grad()
def export(model, batches, chars, path='nanogpt_int8.hex', alpha=0.6):
    """Quantize the whole model to integers and write it to `path`. Returns the scale of the final scores."""
    peak, f = calibrate(model, batches), HexFile()
    get = lambda p: p.detach().cpu().double()

    def norm(ln, z, W):
        """LayerNorm gain and offset. The SmoothQuant balance s and the activation scale sx are folded into
        them, so smoothing costs the chip nothing. All matrices that read this vector share one s."""
        s  = z.pow(alpha) / W.abs().amax(0).pow(1 - alpha)
        sx = (z / s).amax() / 127
        gain, offset = get(ln.weight) / (s * sx) * 256, get(ln.bias) / (s * sx) * 256
        both = torch.stack([gain, offset], 1).flatten()
        assert both.abs().max() < 32768
        f.put(to_int(both, 32767).tolist(), 2)
        return s, sx

    def matrix(W, bias, sx):
        """8-bit weights with one scale per matrix; 8 biases are stored in front of every 8 rows."""
        sw = W.abs().max() / 127
        W8 = to_int(W / sw, 127).tolist()
        if bias is not None:
            b = to_int(bias / (sw * sx), 1e9)
            assert b.abs().max() < 32768
        for r in range(0, len(W8), 8):
            if bias is not None:
                f.put(b[r:r + 8].tolist(), 2)
            for row in W8[r:r + 8]:
                f.put(row, 1)
        return sw * sx                               # what "1" in the 32-bit sum is worth

    f.note('nanoGPT, integers only. Written by Software/Quantization/Quantization.py')
    f.note('One line is one 128-bit memory word (16 bytes, byte 0 on the right), in the order the chip reads them.')
    f.note('characters: ' + ''.join(chars).encode().hex())
    f.note(f'token embedding, {len(chars)} characters x 64')
    f.put(to_int(get(model.token_embedding_table.weight) * EMBED, 127).flatten().tolist(), 1)
    f.note('position embedding, 32 positions x 64')
    f.put(to_int(get(model.position_embedding_table.weight) * EMBED, 127).flatten().tolist(), 1)

    for l, block in enumerate(model.blocks):
        # The scale factors depend on the matrices behind them, so leave room and fill them in at the end.
        f.note(f'layer {l}: scale factors q, k, v, softmax, attention, proj, fc1, fc2')
        room = len(f.lines); f.put([0] * 32, 1)
        q, k, v = (torch.cat([get(getattr(h, n).weight) for h in block.sa.heads]) for n in ('query', 'key', 'value'))
        sq, sk, sv, so, sh = (peak[f'{l}.{c}'] / 127 for c in 'qkvoh')
        f.note(f'layer {l}: first LayerNorm, gain and offset')
        s, sx = norm(block.ln1, peak[f'{l}.z1'], torch.cat([q, k, v]))
        f.note(f'layer {l}: query, 64 x 64');  uq = matrix(q * s, None, sx)
        f.note(f'layer {l}: key, 64 x 64');    uk = matrix(k * s, None, sx)
        f.note(f'layer {l}: value, 64 x 64');  uv = matrix(v * s, None, sx)
        f.note(f'layer {l}: proj, 64 x 64');   up = matrix(get(block.sa.proj.weight), get(block.sa.proj.bias), so)
        f.note(f'layer {l}: second LayerNorm, gain and offset')
        fc1, fc2 = block.ffwd.net[0], block.ffwd.net[2]
        s, sx = norm(block.ln2, peak[f'{l}.z2'], get(fc1.weight))
        f.note(f'layer {l}: fc1, 256 x 64');   u1 = matrix(get(fc1.weight) * s, get(fc1.bias), sx)
        f.note(f'layer {l}: fc2, 64 x 256');   u2 = matrix(get(fc2.weight), get(fc2.bias), sh)
        softmax = sq * sk / math.sqrt(q.shape[1] // len(block.sa.heads)) * EXP_STEP
        fields  = [m | n << 16 for m, n in map(fraction, (uq / sq, uk / sk, uv / sv, softmax))]
        fields += [round(float(2 ** 22 * sv / so))]                         # softmax sum -> average of the values
        fields += [m | n << 16 for m, n in map(fraction, (up * RESIDUAL, u1 / sh, u2 * RESIDUAL))]
        tmp = HexFile(); tmp.put(fields, 4); f.lines[room:room + 2] = tmp.lines

    f.note('scale factor of the final scores (includes the temperature)')
    room = len(f.lines); f.put([0] * 16, 1)
    f.note('last LayerNorm, gain and offset')
    W = get(model.lm_head.weight)
    s, sx = norm(model.ln_f, peak['zf'], W)
    f.note(f'scores of the next character, {len(chars)} x 64'); u = matrix(W * s, get(model.lm_head.bias), sx)
    m, n = fraction(u * EXP_STEP / TEMPERATURE)
    tmp = HexFile(); tmp.put([m | n << 16, 0, 0, 0], 4); f.lines[room:room + 1] = tmp.lines
    with open(path, 'w', newline='\n') as out:
        out.write('\n'.join(f.lines) + '\n')
    print(f'[Integer-only export] {path}: {f.words} words of 128 bits = {f.words * 16 / 1024:.1f} KB')
    return float(u)
