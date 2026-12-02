"""CPU check of contrastive speech on a tiny random Qwen3: pushing with the reference itself gives
exactly the unpushed text; a different push changes it; PromptAdder touches prompt positions only."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from receivers import PromptAdder, contrastive_generate


class Tok:
    eos_token_id = 99

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


if __name__ == "__main__":
    torch.manual_seed(0)
    lm = Qwen3ForCausalLM(Qwen3Config(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, intermediate_size=64, head_dim=8)).eval()
    ad = PromptAdder(lm, 0)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    A = torch.zeros(5, 32)
    A[2:] = 3 * torch.randn(3, 32)
    B = torch.zeros(5, 32)
    B[2:] = 3 * torch.randn(3, 32)
    none = contrastive_generate(lm, ad, Tok(), ids, None, None, max_new_tokens=12)
    same = contrastive_generate(lm, ad, Tok(), ids, A, A, max_new_tokens=12)
    diff = contrastive_generate(lm, ad, Tok(), ids, A, B, gamma=3.0, max_new_tokens=12)
    print("none:", none, "\nsame:", same, "\ndiff:", diff)
    assert same == none and diff != none
    with torch.no_grad():
        ad.A = A
        l1 = lm(torch.tensor([[1, 2, 3, 4, 5, 6, 7]])).logits
        ad.A = None
        l0 = lm(torch.tensor([[1, 2, 3, 4, 5, 6, 7]])).logits
    ch = (l1 - l0).abs().sum(-1)[0] > 1e-6
    assert not ch[:2].any() and ch[2:].all()          # later positions see the push through attention
    print("speech checks OK")
