from __future__ import annotations
import os
from typing import Optional
from litellm import completion

class LLMClient:
    """
    Provider-agnostic LLM client via litellm. Configure with:
      - env LITELLM_MODEL (e.g., "openai/gpt-4o-mini", "anthropic/claude-3-haiku")
      - corresponding API key env vars (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
    """
    def __init__(self, model: Optional[str] = None):
        self.model = model or os.getenv("LITELLM_MODEL")
        if not self.model:
            raise RuntimeError("Set LITELLM_MODEL or pass model=... to LLMClient")

    def chat(self, system: str, user: str) -> str:
        resp = completion(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
        )
        return resp["choices"][0]["message"]["content"]
