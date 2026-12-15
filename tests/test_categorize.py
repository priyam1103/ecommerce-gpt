import torch

from ecommerce_gpt.categorize import EOS_ID, format_prompt, generate_until_eos, predict_category
from ecommerce_gpt.gpt_model import GPT_CONFIG_124M, GPTModel
from ecommerce_gpt.tokenizer import get_tokenizer

SMALL = {**GPT_CONFIG_124M, "context_length": 256, "emb_dim": 16, "n_heads": 2, "n_layers": 1}


def test_prompt_matches_fine_tuning_template_exactly():
    assert format_prompt("Silver ring") == (
        "Below is an instruction that describes a task.\n\n"
        "### Instruction:\n Categorize product\n\n"
        "### Input:\nSilver ring\n\n"
        "### Output:\n")


class FixedNext(torch.nn.Module):
    """Always predicts the same next-token sequence, for testing decoding."""

    def __init__(self, sequence, vocab=50257):
        super().__init__()
        self.sequence, self.vocab, self.calls = sequence, vocab, 0

    def forward(self, idx):
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab)
        logits[:, -1, self.sequence[min(self.calls, len(self.sequence) - 1)]] = 1.0
        self.calls += 1
        return logits


def test_generation_stops_before_eos():
    out = generate_until_eos(FixedNext([5, 6, EOS_ID, 7]), torch.tensor([[1, 2]]), 10, 256)
    assert out.tolist() == [[1, 2, 5, 6]]


def test_generation_respects_max_new_tokens():
    out = generate_until_eos(FixedNext([9]), torch.tensor([[1]]), 4, 256)
    assert out.shape == (1, 5)


def test_predict_returns_stripped_text():
    torch.manual_seed(0)
    model = GPTModel(SMALL).eval()
    prediction = predict_category(model, "Silver ring", get_tokenizer(), "cpu", max_new_tokens=3)
    assert prediction == prediction.strip()


def test_overlong_title_is_rejected():
    model = GPTModel(SMALL).eval()
    try:
        predict_category(model, "ring " * 300, get_tokenizer(), "cpu")
    except ValueError as error:
        assert "limit is 256" in str(error)
    else:
        raise AssertionError("expected ValueError")
