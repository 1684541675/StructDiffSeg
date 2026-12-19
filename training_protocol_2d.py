"""GMS-inspired epoch scheduler with a nonzero first training LR.

The schedule is intentionally adapted from GMS: a linear warmup followed by
cosine decay. Short diagnostic runs automatically shorten warmup. The final
scheduler step reaches eta_min; the LR used in each epoch is logged separately.
"""
import math
import torch


def effective_warmup(epochs, requested):
    if epochs < 1 or requested < 0:
        raise ValueError("epochs must be positive and warmup nonnegative")
    return min(requested, max(epochs - 1, 0))


def lr_factor(step, epochs, warmup, min_factor):
    if epochs < 1 or not 0 <= warmup < epochs or not 0 <= min_factor <= 1:
        raise ValueError("Invalid schedule parameters")
    step = max(0, min(step, epochs))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (epochs - warmup)
    return min_factor + (1 - min_factor) * (1 + math.cos(math.pi * progress)) / 2


def make_scheduler(optimizer, args):
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr)
    warmup = effective_warmup(args.epochs, args.warmup_epochs)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, args.epochs, warmup,
                                         args.min_lr / args.lr))
