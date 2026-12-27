import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image

from data import RGBD
from models.PRNet import PRNet


@torch.inference_mode()
def predict(model, root, batch_size):
    device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(RGBD(root), batch_size=batch_size, num_workers=2)
    for rgb, depth, pseudo, (names, (heights, widths)) in loader:
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            a, b, c, d = model(rgb.to(device), depth.to(device), pseudo.to(device))
            logits = a + b + c + d
        for i, name in enumerate(names):
            size = (int(heights[i]), int(widths[i]))
            y = F.interpolate(logits[i : i + 1], size=size, mode="bilinear", align_corners=False)
            y = y.float().sigmoid().cpu().numpy()[0, 0]
            yield name, (y - y.min()) / (y.max() - y.min() + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("datasets/test"), help="One dataset or a directory of datasets"
    )
    weights = Path("PRNet_best.pth")
    if not weights.is_file():
        weights = Path("checkpoints") / weights
    parser.add_argument("--weights", type=Path, default=weights)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PRNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    roots = (
        [args.data]
        if (args.data / "RGB").is_dir()
        else sorted(p for p in args.data.iterdir() if (p / "RGB").is_dir())
    )
    if not roots:
        parser.error("No RGB directory found")
    for root in roots:
        dest = args.output / root.name
        dest.mkdir(parents=True, exist_ok=True)
        print(root.name, flush=True)
        for name, y in predict(model, root, args.batch_size):
            Image.fromarray((y * 255).astype(np.uint8)).save(dest / (name + ".png"))


if __name__ == "__main__":
    main()
