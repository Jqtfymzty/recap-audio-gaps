"""A standalone head over encoded features. No upstream encoders are bundled."""
import torch
from torch import nn
from torch.nn import functional as F


class FusionHead(nn.Module):
    """Two context-conditioned queries with a gated sentiment prediction.

    Inputs: [B, T, 768] token embeddings, [B, T] content mask (special
    tokens excluded), and two [B, 8, 128] outputs from the AV generators.
    """

    def __init__(self, pooling: str = "query"):
        super().__init__()
        if pooling not in ("query", "mean"):
            raise ValueError("pooling must be query or mean")
        self.pooling = pooling
        self.norm = nn.LayerNorm(128)
        self.context = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(256, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.from_context = nn.Linear(48, 1)
        self.control = nn.Sequential(nn.Linear(96, 1), nn.Sigmoid())
        if pooling == "query":
            self.query = nn.Parameter(torch.randn(2, 768) * 0.03)
            self.adapter = nn.Sequential(
                nn.Linear(48, 16), nn.Tanh(), nn.Linear(16, 2 * 768, bias=False)
            )
        self.word = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(768, 48), nn.LayerNorm(48),
            nn.GELU(), nn.Dropout(0.2),
        )
        self.from_word = nn.Linear(48, 1)

    def pool(self, tokens, mask, context):
        # Fall back to the first token if a sequence has no content tokens.
        keep = mask.bool().clone()
        keep[:, 0] |= ~keep.any(dim=1)
        weight = keep.to(tokens.dtype) / keep.sum(dim=1, keepdim=True)
        mean = (weight.unsqueeze(1) @ tokens).squeeze(1)
        if self.pooling == "mean":
            return mean

        queries = self.query + 0.18 * self.adapter(context).reshape(-1, 2, 768)
        logits = queries @ tokens.transpose(1, 2)
        attention = logits.masked_fill(~keep[:, None], -torch.inf).softmax(dim=-1)
        return 0.25 * mean + 0.75 * (attention @ tokens).mean(dim=1)

    def forward(self, tokens, mask, audio, vision):
        if tokens.ndim != 3 or tokens.shape[-1] != 768 or not tokens.size(1):
            raise ValueError("expected [batch, nonempty sequence, 768] tokens")
        if mask.shape != tokens.shape[:2]:
            raise ValueError("content mask must match the first two token axes")
        if audio.shape != vision.shape or audio.shape != (len(tokens), 8, 128):
            raise ValueError("expected two [batch, 8, 128] AV tensors")
        av = torch.stack([audio.mean(1), vision.mean(1)], dim=1)
        context = self.context(self.norm(av).flatten(1))
        word = self.word(self.pool(tokens, mask, context))
        lexical = self.from_word(word).flatten()
        gate = 0.15 + 0.7 * self.control(torch.cat([word, context], dim=1)).flatten()
        fused = gate * lexical + (1 - gate) * self.from_context(context).flatten()
        return fused, lexical


def objective(prediction, target):
    """Main sentiment loss plus auxiliary lexical supervision."""
    fused, lexical = prediction
    y = target.flatten()
    if fused.shape != y.shape or lexical.shape != y.shape:
        raise ValueError("need one target per prediction")
    return F.smooth_l1_loss(fused, y, beta=0.4) + 0.25 * F.smooth_l1_loss(
        lexical, y, beta=0.4
    )
