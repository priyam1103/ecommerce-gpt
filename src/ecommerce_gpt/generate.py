"""Text generation: turn the model's logits into new tokens, one at a time.

Each step: feed the sequence in, take the logits at the last position
(the prediction for the next token), pick the highest-scoring token
(greedy), append it, and repeat.
"""

import torch


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    model:          the GPT model
    idx:            (batch, num_tokens) token IDs to continue from
    max_new_tokens: how many tokens to add
    context_size:   the longest sequence the model accepts
    returns:        (batch, num_tokens + max_new_tokens) token IDs
    """

    torch.device("cuda")
    for _ in range(max_new_tokens):
        # Keep only the last context_size tokens if the sequence got too long
        idx_cond = idx[:, -context_size:]

        # Predict without tracking gradients (no training here)
        with torch.no_grad():
            logits = model(idx_cond)  # (batch, num_tokens, vocab_size)

        # Only the last position predicts the next token
        logits = logits[:, -1, :]  # (batch, vocab_size)

        # Greedy: pick the token with the highest score
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append it and go again
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, num_tokens + 1)

    return idx


if __name__ == "__main__":
    from ecommerce_gpt.gpt_model import GPT_CONFIG_124M, GPTModel
    from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids, token_ids_to_text

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()  # turn off dropout

    tokenizer = get_tokenizer()
    start = "Hello, I am"
    idx = text_to_token_ids(start, tokenizer)

    out = generate_text_simple(
        model=model,
        idx=idx,
        max_new_tokens=10,
        context_size=GPT_CONFIG_124M["context_length"],
    )

    print("Start text: ", start, idx.tolist())
    print("Output IDs: ", out.tolist())
    print("Output text:", token_ids_to_text(out, tokenizer))
    print("\nThe model is untrained, so the words are random, but each one was")
    print("picked by the model's own logits, one token at a time.")
