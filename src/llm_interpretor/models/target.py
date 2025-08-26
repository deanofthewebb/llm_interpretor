from dataclasses import dataclass
from typing import List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

@dataclass
class ForwardOutputs:
    logits: torch.Tensor
    hidden_states: List[torch.Tensor]
    attentions: Optional[List[torch.Tensor]]

class TargetLM:
    """
    Thin wrapper around a causal LM (GPT-2 style) for:
      - tokenization
      - generating outputs with hidden states & attentions
    """
    def __init__(self, model_name: str = "sshleifer/tiny-gpt2", device: str = "cpu"):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.model.config.output_hidden_states = True
        self.model.config.output_attentions = True

    @torch.inference_mode()
    def forward(self, text: str) -> ForwardOutputs:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model(**inputs, output_hidden_states=True, output_attentions=True)
        return ForwardOutputs(
            logits=out.logits,
            hidden_states=list(out.hidden_states),  # tuple -> list
            attentions=list(out.attentions) if out.attentions is not None else None,
        )

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(gen[0], skip_special_tokens=True)

    def embed(self, text: str, layer: int = -1) -> torch.Tensor:
        # Returns mean pooled hidden state at a layer
        outs = self.forward(text)
        hs = outs.hidden_states[layer][0]  # (seq, dim)
        return hs.mean(dim=0)              # (dim,)
