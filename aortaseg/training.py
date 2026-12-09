from contextlib import contextmanager, nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from .losses import volume_loss


def spatial(x, rotation, flips, inverse=False):
    axes = (-3, -2)
    if inverse:
        return torch.rot90(x.flip(flips), -rotation, axes)
    return torch.rot90(x, rotation, axes).flip(flips)


def augment_intensity(x):
    if torch.rand(()) < 0.4:
        x = x + torch.randn_like(x) * 0.08
    if torch.rand(()) < 0.4:
        gamma = torch.empty(()).uniform_(0.75, 1.25).item()
        low = x.min()
        span = (x.max() - low).clamp_min(1e-8)
        x = ((x - low) / span).pow(gamma) * span + low
    if torch.rand(()) < 0.4:
        x = x + torch.empty(()).uniform_(-0.15, 0.15).item()
    return x


@contextmanager
def preserve_batch_norm(model):
    saved = []
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm3d) and layer.track_running_stats:
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(layer, name)
                saved.append((layer, name, value))
                setattr(layer, name, value.clone())
    try:
        yield
    finally:
        for layer, name, value in saved:
            setattr(layer, name, value)


def case_loss(
    model,
    criterion,
    images,
    labels,
    boxes,
    shape,
    batch_size,
    patch_weight=1.0,
    volume_weight=1.0,
    augment=True,
):
    rotation = 0
    flips = []
    if augment:
        rotation = int(torch.rand(()) < 0.5)
        flips = [axis for axis in (-3, -2) if torch.rand(()) < 0.5]
        images = augment_intensity(images)

    def forward(x, y):
        outputs = model(x, return_all=True)
        return outputs[0], criterion(outputs, y)

    patch_loss = images.new_zeros(())
    predictions = []
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        logits, loss = checkpoint(
            forward,
            spatial(x, rotation, flips),
            spatial(y, rotation, flips),
            use_reentrant=False,
            context_fn=lambda: (nullcontext(), preserve_batch_norm(model)),
        )
        patch_loss = patch_loss + loss * (len(x) / len(images))
        if volume_weight:
            predictions.append(spatial(logits, rotation, flips, inverse=True))
    total = patch_weight * patch_loss
    if volume_weight:
        total = total + volume_weight * volume_loss(
            criterion, torch.cat(predictions), labels, boxes, shape
        )
    return total
