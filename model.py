"""
Stage 1: thin wrapper around a HuggingFace model.
We still use HF to load weights + tokenizer (reimplementing GPT-2 weight loading
by hand is a distraction), but WE write the generation loop ourselves —
no .generate(), no pipeline().
"""
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class MiniEngineModel:
    def __init__(self, model_name: str = "gpt2", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {model_name} on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # disable dropout etc, we're doing inference only

        self.eos_token_id = self.tokenizer.eos_token_id

    @torch.no_grad()  # no gradients needed for inference, saves memory + compute
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: (batch, seq_len) token ids
        returns: (batch, seq_len, vocab_size) logits
        This is the ENTIRE forward pass — no caching yet. Every call recomputes
        attention over the full sequence from scratch. That's the point of
        Stage 1: feel how wasteful this is before we fix it in Stage 2.
        """
        outputs = self.model(input_ids=input_ids)
        return outputs.logits

    def encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text, return_tensors="pt")
        return ids.to(self.device)

    def decode(self, ids: torch.Tensor) -> str:
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)