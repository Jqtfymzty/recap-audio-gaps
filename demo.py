"""Offline CPU smoke test using only synthetic features and sentiment labels."""
import numpy as np
import torch

from fusion import FusionHead, objective
from gaps import choose_start, with_gap
from metrics import METRICS, paired_difference


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    print("Synthetic demonstration only | CPU | no pretrained weights")
    audio = np.ones((12, 74), dtype=np.float32)
    start = choose_start(audio.any(axis=1), "example")
    masked = with_gap(audio, start)
    print("Visible slots:", masked.any(axis=1).astype(int).tolist())

    # An illustrative projection replaces the entire upstream acoustic stack.
    # It is not the model used for the published aggregate measurements.
    n = 12
    intact = torch.randn(n, 12, 74)
    disrupted = intact * torch.from_numpy(masked)
    project = torch.nn.Linear(74, 128).requires_grad_(False)
    tokens = torch.randn(n, 7, 768)
    content = torch.tensor([[0, 1, 1, 1, 1, 1, 0]]).expand(n, -1)
    vision = torch.randn(n, 8, 128)
    labels = torch.tensor([-1.0, 0.0, 1.0] * 4)
    model = FusionHead()

    def predict(x):
        av = torch.nn.functional.adaptive_avg_pool1d(project(x).transpose(1, 2), 8)
        return model(tokens, content, av.transpose(1, 2), vision)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = objective(predict(disrupted), labels)
    loss.backward()
    optimizer.step()
    print(f"One optimizer step | loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        ref = predict(intact)[0].numpy()[None, :]
        alt = predict(disrupted)[0].numpy()[None, :]
    videos = np.repeat(np.arange(6), 2)
    point, low, high = paired_difference(labels.numpy(), ref, alt, videos)
    print("Toy gap minus intact | paired 95% interval")
    for name, value, lo, hi in zip(METRICS, point, low, high):
        print(f"{name:11s} {value:+8.4f}  [{lo:+8.4f}, {hi:+8.4f}]")


if __name__ == "__main__":
    main()
