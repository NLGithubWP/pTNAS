"""Text embedder used when a dataset with text columns is materialized."""

from typing import List, Optional

import torch
from sentence_transformers import SentenceTransformer
from torch_frame.config.text_embedder import TextEmbedderConfig


class GloveTextEmbedding:
    def __init__(self, name: str, device: Optional[torch.device] = None):
        self.model = SentenceTransformer(name, device=device)

    def __call__(self, sentences: List[str]) -> torch.Tensor:
        return torch.from_numpy(self.model.encode(sentences))


def get_text_embedder_cfg(
    model_name: str = "sentence-transformers/average_word_embeddings_glove.6B.300d",
    device: Optional[torch.device] = None,
    batch_size: Optional[int] = 512
) -> TextEmbedderConfig:
    if not device:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return TextEmbedderConfig(
        GloveTextEmbedding(model_name, device=device), batch_size=batch_size
    )
