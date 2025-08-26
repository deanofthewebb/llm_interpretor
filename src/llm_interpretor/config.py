from pydantic import BaseModel, Field
from typing import Optional

class ModelConfig(BaseModel):
    name: str = Field(default="sshleifer/tiny-gpt2")
    device: str = Field(default="cpu")
    max_new_tokens: int = 64

class RunConfig(BaseModel):
    workdir: str = Field(default=".artifacts/run1")

class LabelingConfig(BaseModel):
    enabled: bool = False
    topk: int = 50
    model: Optional[str] = None
