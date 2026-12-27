import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import RGBD, index_images
from models.PRNet import PRNet
from test import predict


def load_backbone(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    state = {k.split("module.", 1)[-1]: v for k, v in state.items()}
    for encoder in (model.rgb_swin, model.depth_swin):
        own = encoder.state_dict()
        compatible = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
        if not compatible:
            raise ValueError("No matching TransNeXt-Micro backbone weights")
        missing = encoder.load_state_dict(compatible, strict=False).missing_keys
        print(f"Loaded {len(compatible)} backbone tensors, {len(missing)} uninitialized")


def saliency_loss(logits, mask):
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    p = logits.sigmoid()
    inter = (p * mask).sum((2, 3))
    union = (p + mask).sum((2, 3)) - inter
    return bce + (1 - (inter + 1e-6) / (union + 1e-6)).mean()


def validate(model, root):
    labels = index_images(root / "GT")
    total = 0.0
    for name, pred in predict(model, root, 1):
        with Image.open(labels[name]) as im:
            gt = np.asarray(im.convert("L"), np.float32)
        total += np.abs(pred - gt / (gt.max() + 1e-8)).mean()
    return total / len(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/train"))
    parser.add_argument("--val", type=Path, default=Path("datasets/test/NLPR"))
    parser.add_argument("--backbone", type=Path, default=Path("transnext_micro_224_1k.pth"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    model = PRNet()
    load_backbone(model, args.backbone)
    model.to(device)
    loader = DataLoader(
        RGBD(args.data, training=True), batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = 5e-5 * 0.1 ** (epoch // 100)
        for batch in loader:
            rgb, depth, pseudo, mask = (t.to(device) for t in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                outputs = model(rgb, depth, pseudo)
                loss = sum(saliency_loss(y, mask) for y in outputs)
            loss.backward()
            # Accumulate the global norm in float64 to avoid overflow on large gradients.
            with torch.no_grad():
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                norm = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads]).norm()
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite gradient")
                scale = (0.5 / (norm + 1e-6)).clamp(max=1.0)
                for grad in grads:
                    grad.mul_(scale)
            optimizer.step()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        if epoch < min(71, args.epochs):
            continue
        mae = validate(model, args.val)
        print(f"Epoch {epoch} validation MAE {mae:.6f}", flush=True)
        if mae < best:
            best = mae
            torch.save(model.state_dict(), args.output / "PRNet_best.pth")


if __name__ == "__main__":
    main()
