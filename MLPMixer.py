# ==============================
# nanoGPT MLP-Mixer — Fully Commented Educational Version
# Goal: Replace Self-Attention with a simple Token Mixing MLP (Attention-Free architecture)
# Key concepts: Token Mixing, Channel Mixing, Dense Matrix Multiplication, Hardware Efficiency
# Reference: MLP-Mixer (Tolstikhin et al., 2021) - "An all-MLP Architecture for Vision"
# ==============================

import torch
import torch.nn as nn
from torch.nn import functional as F

# ------------------------------
# Hyperparameters (identical to Base.py for fair comparison)
# ------------------------------
batch_size   = 16   # how many independent sequences we process in parallel (B)
block_size   = 32   # maximum context length the model can see (T) — FIXED for MLP-Mixer!
max_iters    = 5000 # total training steps
eval_interval= 100  # evaluate every this many steps
learning_rate= 1e-3 # AdamW learning rate (slightly higher for tiny models)
device       = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters   = 200  # number of mini-batches to average for eval loss
n_embd       = 64   # token embedding size (also the model width C)
n_layer      = 4    # number of Mixer blocks (same depth as Transformer)
dropout      = 0.0  # dropout disabled for simplicity/fast convergence here

# MLP-Mixer specific: expansion ratio for MLPs
mlp_expansion = 4   # hidden layer size = mlp_expansion * input_dim

torch.manual_seed(1337)  # reproducibility of sampling, init, batching

# ------------------------------
# Load plain-text corpus (tiny Shakespeare)
# ------------------------------
# Expect an 'input.txt' in the current dir. This is a single long string.
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# ------------------------------
# Character-level vocabulary
# ------------------------------
# Build a set of unique characters, then sort for a stable index order.
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Two-way mapping: character <-> integer id
stoi   = {ch: i for i, ch in enumerate(chars)}
itos   = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]            # string -> list[int]
decode = lambda l: ''.join([itos[i] for i in l])   # list[int] -> string

# ------------------------------
# Train/validation split on the tokenized stream
# ------------------------------
# We tokenize once, then split the long 1-D stream into train/val segments.
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))   # 90% for training
train_data = data[:n]
val_data   = data[n:]

# ------------------------------
# Mini-batch loader: returns (x, y) pairs
# ------------------------------
# x: (B, T) current tokens
# y: (B, T) target tokens = tokens shifted by +1 (next-char prediction)
def get_batch(split: str):
    # Choose source stream
    src = train_data if split == 'train' else val_data
    # Random start indices so that [i, i+T) and [i+1, i+T+1) are valid slices
    ix = torch.randint(len(src) - block_size, (batch_size,))
    # Stack contiguous windows into a batch
    x = torch.stack([src[i : i + block_size]       for i in ix])  # (B, T)
    y = torch.stack([src[i + 1 : i + block_size+1] for i in ix])  # (B, T)
    # Move to target device
    x, y = x.to(device), y.to(device)
    return x, y

# ------------------------------
# Loss estimator (no grad): returns mean train/val loss over several mini-batches
# ------------------------------
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()  # turn off dropout, use running stats if any
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)  # forward computes loss when targets provided
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()  # back to training mode
    return out

# ==============================
# MLP-Mixer Components
# ==============================
#
# Key Insight: Why MLP-Mixer?
# ---------------------------
# Traditional Transformers use Self-Attention to mix information across tokens.
# Attention is powerful but has some complexities:
#   - O(T^2) computation for sequence length T
#   - Softmax requires finding max, then exp, then normalization — multi-pass
#   - Irregular memory access patterns can hurt GPU/TPU efficiency
#
# MLP-Mixer takes a radically simple approach:
#   - Replace Attention with a plain MLP that operates across the "token" dimension
#   - ALL operations become dense matrix multiplications (GEMMs)
#   - GEMMs are what GPUs/TPUs are optimized for — maximum hardware utilization
#
# Trade-off:
#   - Simplicity and speed vs. the flexibility of attention
#   - Fixed sequence length (the Token Mixing MLP has fixed input/output size)
#   - No dynamic, content-based routing (every token "attends" to all others equally)
#
# Architecture Overview:
# ----------------------
#   Input: (B, T, C) — batch of sequences
#
#   For each Mixer Block:
#     1. Token Mixing:  Mix information ACROSS tokens (communication between positions)
#        - Transpose to (B, C, T)
#        - Apply MLP: T -> T for each channel independently
#        - Transpose back to (B, T, C)
#
#     2. Channel Mixing: Mix information WITHIN each token (same as FFN in Transformer)
#        - Apply MLP: C -> C for each token independently
#
#   Output: (B, T, C)
#
# Hardware Efficiency:
# --------------------
# Both Token Mixing and Channel Mixing are just matrix multiplications:
#   - No Softmax (avoids multi-pass computation)
#   - No attention masks (no conditional branches)
#   - No irregular memory access (fully dense, predictable patterns)
#   - Perfect for tensor cores on modern GPUs and TPU matrix units
#
# This makes MLP-Mixer extremely efficient on specialized hardware,
# though it may not match Transformer performance on all tasks.

class TokenMixer(nn.Module):
    """
    Token Mixing MLP — Mixes information across the sequence (token) dimension.

    This replaces Self-Attention in traditional Transformers.
    Instead of learning dynamic attention patterns, we learn a fixed linear mapping
    that mixes all token positions.

    Input:  (B, T, C)
    Output: (B, T, C)

    Key operation:
      - Transpose: (B, T, C) -> (B, C, T)   — now T is the last dimension
      - MLP:       (B, C, T) -> (B, C, T)   — mix across T for each channel
      - Transpose: (B, C, T) -> (B, T, C)   — restore original shape

    LIMITATION: The MLP has fixed size (T -> hidden -> T), so sequence length
    must always equal block_size. This is the main trade-off of MLP-Mixer.
    """
    def __init__(self, seq_len: int, n_embd: int):
        super().__init__()
        # MLP that operates on the sequence dimension
        # Input: seq_len (T), Output: seq_len (T)
        # We use a simple 2-layer MLP with expansion
        hidden_dim = seq_len * mlp_expansion
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),     # T -> 4T (expand)
            nn.GELU(),                          # Smooth activation (common in Mixers)
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_len),     # 4T -> T (project back)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, C)

        # Step 1: Transpose to put sequence dimension last
        # (B, T, C) -> (B, C, T)
        # Now we can apply a Linear layer across T (treating C as batch-like dimension)
        x = x.transpose(1, 2)  # (B, C, T)

        # Step 2: Apply MLP across the token dimension
        # For each of the C channels, we have a (B, T) matrix
        # The Linear layer maps T -> T, mixing all token positions
        #
        # Conceptually: each channel independently "learns" how to combine
        # information from all positions. This is like a fixed attention pattern
        # that's the same for all inputs (no content-based routing).
        x = self.mlp(x)  # (B, C, T)

        # Step 3: Transpose back to original shape
        # (B, C, T) -> (B, T, C)
        x = x.transpose(1, 2)  # (B, T, C)

        return x


class ChannelMixer(nn.Module):
    """
    Channel Mixing MLP — Mixes information within each token's feature dimension.

    This is identical to the FeedForward (FFN) in traditional Transformers.
    It operates independently on each token position.

    Input:  (B, T, C)
    Output: (B, T, C)

    Each token's C-dimensional vector is transformed by:
      C -> 4C -> C  (expand then project)
    """
    def __init__(self, n_embd: int):
        super().__init__()
        hidden_dim = n_embd * mlp_expansion
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),      # C -> 4C (expand)
            nn.GELU(),                          # Smooth activation
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_embd),      # 4C -> C (project back)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, C)
        # MLP is applied to the last dimension (C) for each (B, T) position
        return self.mlp(x)  # (B, T, C)


class MixerBlock(nn.Module):
    """
    MLP-Mixer Block: Token Mixing + Channel Mixing with residual connections.

    Compared to Transformer Block:
      - Token Mixing replaces Self-Attention (cross-position communication)
      - Channel Mixing is the same as FeedForward (within-position transformation)

    Both sub-layers use pre-norm (LayerNorm before) and residual connections.

    Input:  (B, T, C)
    Output: (B, T, C)
    """
    def __init__(self, seq_len: int, n_embd: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.token_mixer = TokenMixer(seq_len, n_embd)

        self.ln2 = nn.LayerNorm(n_embd)
        self.channel_mixer = ChannelMixer(n_embd)

    def forward(self, x: torch.Tensor):
        # Pre-norm architecture with residual connections (same as Transformer)
        x = x + self.token_mixer(self.ln1(x))    # (B, T, C) — Token Mixing
        x = x + self.channel_mixer(self.ln2(x))  # (B, T, C) — Channel Mixing
        return x


# ==============================
# Language Model (character-level) with MLP-Mixer
# ==============================
class MixerLM(nn.Module):
    """
    A minimal character-level language model using MLP-Mixer instead of Transformer.

    Key differences from Transformer (Base.py):
      - No Self-Attention — replaced by Token Mixing MLP
      - Fixed sequence length (block_size) required — no variable-length input
      - All operations are dense matrix multiplications — hardware efficient

    Inputs:
      - idx: LongTensor of shape (B, T) with token ids (T MUST equal block_size)
      - targets: optional LongTensor (B, T) for loss computation

    Returns:
      - logits: (B, T, vocab_size) unnormalized scores per token position
      - loss:   scalar cross-entropy if targets is not None, else None
    """
    def __init__(self):
        super().__init__()
        # Token embeddings (no positional embeddings needed!)
        # The Token Mixing MLP implicitly learns positional information
        # because it has separate weights for each position.
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # Optional: We can still add positional embeddings for extra signal
        # self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Stack of Mixer blocks (depth = n_layer)
        self.blocks = nn.Sequential(*[MixerBlock(block_size, n_embd) for _ in range(n_layer)])

        self.ln_f   = nn.LayerNorm(n_embd)              # final LayerNorm
        self.lm_head= nn.Linear(n_embd, vocab_size)     # project to vocabulary logits

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape  # (batch, time)

        # IMPORTANT: MLP-Mixer requires fixed sequence length
        # The TokenMixer MLP is sized for block_size, so T must match
        assert T == block_size, f"MLP-Mixer requires T == block_size ({block_size}), got T={T}"

        # 1) Embed tokens
        x = self.token_embedding_table(idx)  # (B, T, C)

        # Note: Unlike Transformer, we don't need explicit positional embeddings!
        # The TokenMixer MLP has separate weight columns for each position,
        # so positional information is implicitly encoded in the weights.
        # (Position i's contribution to position j is learned as weight W[i,j])

        # 2) Mixer body — stack of Token Mixing + Channel Mixing blocks
        x = self.blocks(x)  # (B, T, C)
        x = self.ln_f(x)    # (B, T, C)

        # 3) Project to logits over the vocabulary for each position
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # 4) Optional loss: flatten batch+time to one dimension for cross-entropy
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)        # (B*T, vocab_size)
            targets = targets.view(B * T)          # (B*T,)
            loss    = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        """
        Autoregressive sampling for MLP-Mixer.

        IMPORTANT DIFFERENCE from Transformer:
        Since MLP-Mixer requires fixed sequence length (block_size), we must:
          1. Always pad/crop the input to exactly block_size tokens
          2. Use the last position's prediction for the next token

        This is a limitation compared to Transformers which handle variable lengths.

        Args:
          - idx: (B, T) current context token ids (T can be < block_size)
          - max_new_tokens: number of tokens to generate

        Returns:
          - idx: (B, T + max_new_tokens) with newly sampled tokens appended
        """
        for _ in range(max_new_tokens):
            # 1) Prepare input of exactly block_size tokens
            # If we have more, crop. If less, we need to pad (using last tokens repeated or zeros).
            if idx.size(1) >= block_size:
                # Take the last block_size tokens
                idx_cond = idx[:, -block_size:]  # (B, block_size)
            else:
                # Pad with zeros on the left to reach block_size
                # (In practice, you might want smarter padding strategies)
                pad_len = block_size - idx.size(1)
                idx_cond = F.pad(idx, (pad_len, 0), value=0)  # (B, block_size)

            # 2) Forward pass — MLP-Mixer processes the full fixed-length sequence
            logits, _ = self(idx_cond)       # logits: (B, block_size, vocab_size)
            logits = logits[:, -1, :]        # take prediction at last position (B, vocab_size)

            # 3) Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)

            # 4) Sample one token id per batch from the categorical distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 5) Append to the running sequence (grows time dimension by 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx

# ------------------------------
# Instantiate model & optimizer
# ------------------------------
model = MixerLM().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# Print model info
total_params = sum(p.numel() for p in model.parameters())
print(f"MLP-Mixer Language Model: {total_params:,} parameters")
print(f"Architecture: {n_layer} Mixer blocks, {n_embd} embedding dim, {block_size} fixed seq len")
print()
print("Key characteristics:")
print("  - No Self-Attention — replaced by Token Mixing MLP")
print("  - Fixed sequence length (T must always = block_size)")
print("  - All operations are dense GEMMs — optimal for GPU/TPU")
print()

# ------------------------------
# Training loop
# ------------------------------
for iter in range(max_iters):

    # Periodically estimate mean train/val loss (helps sanity-check overfitting)
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 1) Sample a fresh mini-batch
    xb, yb = get_batch('train')          # xb, yb: (B, T)

    # 2) Forward pass + loss
    logits, loss = model(xb, yb)

    # 3) Backprop + optimizer update
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ------------------------------
# Text generation demo
# ------------------------------
# Start from a single "zero" token; will be padded to block_size internally
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# Sample 500 new tokens autoregressively, then decode ids back to text.
generated = model.generate(context, max_new_tokens=500)[0].tolist()
print(decode(generated))

