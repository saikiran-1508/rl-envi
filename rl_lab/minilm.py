"""Read the cached MiniLM checkpoint directly with PyTorch and safetensors.

The first five blocks and most of block six stay frozen. We can compute them
once per distinct sentence. Only the last feed-forward projection changes.
"""

from pathlib import Path
import os

import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import load_file

MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
REVISION = "c9a2bfebc254878aee8c3aca9e6844d5bbb102d1"


def model_folder():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    default = hub / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    path = Path(os.environ.get("MINILM_DIR", default))
    if not all((path / name).is_file() for name in ("tokenizer.json", "model.safetensors")):
        raise FileNotFoundError(f"Missing MiniLM files in {path}. See README.md for setup.")
    return path


class MiniLM:
    def __init__(self):
        folder = model_folder()
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=128)
        self.w = load_file(str(folder / "model.safetensors"))
        # This is an existing weight matrix from MiniLM, not a new classifier.
        self.projection = nn.Linear(1536, 384)
        self.restore_original()

    def restore_original(self):
        self.projection.load_state_dict({
            k: self.w["encoder.layer.5.output.dense." + k] for k in ("weight", "bias")
        })

    def _norm(self, x, name):
        return F.layer_norm(x, (384,), self.w[name + ".weight"], self.w[name + ".bias"], 1e-12)

    @torch.no_grad()
    def freeze_features(self, texts):
        """MiniLM uses six BERT blocks with 12 attention heads of width 32."""
        tokens = self.tokenizer.encode_batch(texts)
        ids = torch.tensor([t.ids for t in tokens])
        mask = torch.tensor([t.attention_mask for t in tokens], dtype=torch.bool)
        batch, width = ids.shape
        x = (self.w["embeddings.word_embeddings.weight"][ids]
             + self.w["embeddings.position_embeddings.weight"][:width]
             + self.w["embeddings.token_type_embeddings.weight"][0])
        x = self._norm(x, "embeddings.LayerNorm")

        for layer in range(6):
            prefix = f"encoder.layer.{layer}."

            def linear(tensor, name):
                key = prefix + name
                return F.linear(tensor, self.w[key + ".weight"], self.w[key + ".bias"])

            def heads(name):
                vector = linear(x, "attention.self." + name)
                return vector.reshape(batch, width, 12, 32).transpose(1, 2)

            attention = F.scaled_dot_product_attention(
                heads("query"), heads("key"), heads("value"), attn_mask=mask[:, None, None, :]
            )
            merged = attention.transpose(1, 2).reshape(batch, width, 384)
            x = self._norm(x + linear(merged, "attention.output.dense"),
                           prefix + "attention.output.LayerNorm")
            hidden = F.gelu(linear(x, "intermediate.dense"))
            if layer == 5:
                return hidden, x, mask.unsqueeze(-1)
            x = self._norm(x + linear(hidden, "output.dense"), prefix + "output.LayerNorm")

    def embeddings(self, features):
        hidden, residual, mask = features
        x = self._norm(residual + self.projection(hidden), "encoder.layer.5.output.LayerNorm")
        pooled = (x * mask).sum(1) / mask.sum(1)
        return F.normalize(pooled, dim=-1)
