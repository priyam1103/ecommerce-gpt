"""Causal multi-head self-attention.

Each token builds a query ("what am I looking for?"), a key ("what do I
contain?") and a value ("what do I pass on?"). Query-key dot products give
attention scores; a causal mask hides future tokens; softmax turns the scores
into attention weights that sum to 1 for each token. Each token's context
vector is the weighted sum of the values it attends to; the heads are then
merged and an output projection combines what the heads found.
"""

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias=False):
        """
        d_in:           size of each input vector
        d_out:          size of each output vector, split evenly across the heads
        context_length: longest sequence supported (size of the causal mask)
        num_heads:      number of attention heads
        dropout:        dropout probability applied to the attention weights
        qkv_bias:       add a bias term to the query/key/value projections
        """
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # dimensions per head

        # Learnable query, key and value projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Output projection: combines the merged head outputs
        self.out_proj = nn.Linear(d_out, d_out)

        self.dropout = nn.Dropout(dropout)

        # Causal mask: 1s above the diagonal mark the future positions to hide.
        # A buffer moves to the GPU with the model but is not trained.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """x (batch, num_tokens, d_in) -> context vectors (batch, num_tokens, d_out)."""
        b, num_tokens, d_in = x.shape

        # 1. Queries, keys, values: (b, num_tokens, d_out)
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # 2. Views per head: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Put heads before tokens so each head works on its own sequence:
        # (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # 3. Attention scores: every query dotted with every key
        # (b, num_heads, num_tokens, head_dim) @ (b, num_heads, head_dim, num_tokens)
        #   -> (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)

        # 4. Causal mask: future positions get -inf, so softmax gives them weight 0
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(mask_bool, -torch.inf)

        # 5. Softmax over the keys -> attention weights (each row sums to 1).
        #    Scores are divided by sqrt(head_dim) first to keep softmax from getting too peaky.
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        # 6. Dropout on the attention weights (active only in training mode)
        attn_weights = self.dropout(attn_weights)

        # 7. Context vectors: weighted sum of the values
        # (b, num_heads, num_tokens, num_tokens) @ (b, num_heads, num_tokens, head_dim)
        #   -> (b, num_heads, num_tokens, head_dim)
        context_vec = attn_weights @ values

        # 8. Merge the heads back into one vector per token:
        # (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, num_heads, head_dim)
        #   -> (b, num_tokens, d_out)
        context_vec = context_vec.transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)

        # 9. Output projection combines the information from all heads
        context_vec = self.out_proj(context_vec)

        return context_vec


if __name__ == "__main__":
    torch.manual_seed(123)

    # 1 sequence, 4 tokens, each a 6-dim vector
    x = torch.rand(1, 4, 6)
    mha = MultiHeadAttention(d_in=6, d_out=6, context_length=8, num_heads=2, dropout=0.0)
    mha.eval()

    out = mha(x)
    torch.set_printoptions(precision=3, sci_mode=False)
    print("Input shape: ", tuple(x.shape), "  (batch, num_tokens, d_in)")
    print("Output shape:", tuple(out.shape), "  (batch, num_tokens, d_out)")
    print("num_heads:", mha.num_heads, "| head_dim:", mha.head_dim)
    print("\nContext vectors (one row per token):")
    print(out[0])

    # Causal check: changing the last token must not change earlier tokens' outputs
    x2 = x.clone()
    x2[0, 3] = torch.rand(6)
    out2 = mha(x2)
    print("\nAfter changing only token 3:")
    print("  tokens 0-2 unchanged:", torch.allclose(out[0, :3], out2[0, :3]))
    print("  token 3 changed:     ", not torch.allclose(out[0, 3], out2[0, 3]))

    n_params = sum(p.numel() for p in mha.parameters())
    print(f"\nLearnable parameters: {n_params:,}")
