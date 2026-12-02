"""PGD attacks in the l_inf and l_2 balls, and choose_target() for the targeted mode.

pgd_linf() and pgd_l2() are Listings 2 and 3 of the handout.
"""

import torch
import torch.nn.functional as F


def pgd_linf(
    model, x, y, eps, alpha, steps, random_start=True, targeted=False, target=None
):
    """Untargeted or targeted PGD in the l_inf ball.

    Lines of the algorithm: 1-2 random start; 4 gradient of J = loss(f(x'), y), or
    -loss(f(x'), t) if targeted; 5 sign step; 6 limit perturbation; 7 clamp to [0, 1].

    Args:
        model (nn.Module): Classifier in eval mode, taking images in [0, 1].
        x (Tensor): Clean images, shape (B, C, H, W), values in [0, 1].
        y (Tensor): True labels, shape (B,).
        eps (float): Radius of the l_inf ball, e.g. 8/255.
        alpha (float): Step size.
        steps (int): Number of iterations K.
        random_start (bool): Start from a uniform point in the ball.
        targeted (bool): If True, move towards `target` instead of away from y.
        target (Tensor, optional): Target labels, shape (B,).

    Returns:
        Tensor: Adversarial images, shape (B, C, H, W), in [0, 1].
    """
    x = x.clone().detach()
    x_adv = x.clone()
    if random_start:
        x_adv = x_adv + torch.empty_like(x).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        if targeted:
            cost = -F.cross_entropy(logits, target, reduction="sum")
        else:
            cost = F.cross_entropy(logits, y, reduction="sum")
        (grad,) = torch.autograd.grad(cost, x_adv)
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            delta = (x_adv - x).clamp(-eps, eps)
            x_adv = (x + delta).clamp(0, 1)
    return x_adv.detach()


def pgd_l2(
    model, x, y, eps, alpha, steps, random_start=True, targeted=False, target=None
):
    """Untargeted or targeted PGD in the l_2 ball (arguments as pgd_linf).

    Eq. (12) is the random start. Lines of the algorithm: 5 normalised step;
    6 projection onto the ball; 7 clamp to [0, 1].
    """
    x = x.clone().detach()
    x_adv = x.clone()
    B = x.size(0)
    if random_start:
        z = torch.randn_like(x)
        z = z / z.flatten(1).norm(dim=1).view(B, 1, 1, 1)
        u = torch.rand(B, 1, 1, 1, device=x.device)
        x_adv = (x + eps * u ** (1 / x[0].numel()) * z).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        if targeted:
            cost = -F.cross_entropy(logits, target, reduction="sum")
        else:
            cost = F.cross_entropy(logits, y, reduction="sum")
        (grad,) = torch.autograd.grad(cost, x_adv)
        with torch.no_grad():
            g_norm = grad.flatten(1).norm(dim=1).view(B, 1, 1, 1)
            x_adv = x_adv + alpha * grad / (g_norm + 1e-12)
            delta = x_adv - x
            d_norm = delta.flatten(1).norm(dim=1).view(B, 1, 1, 1)
            delta = delta * torch.clamp(eps / (d_norm + 1e-12), max=1.0)
            x_adv = (x + delta).clamp(0, 1)
    return x_adv.detach()


@torch.no_grad()
def choose_target(model, x, y, mode):
    """Choose the target class of every image for the targeted mode.

    Args:
        model (nn.Module): Classifier in eval mode, taking images in [0, 1].
        x (Tensor): Clean images, shape (B, C, H, W), values in [0, 1].
        y (Tensor): True labels, shape (B,).
        mode (str): "next" for (y + 1) mod K, "random" for a uniformly drawn
            class other than y, "least" for the least likely class of the
            clean image.

    Returns:
        Tensor: Target labels, shape (B,); different from y for every
            correctly classified image.
    """
    logits = model(x)
    K = logits.size(1)
    if mode == "next":
        return (y + 1) % K
    if mode == "random":
        shift = torch.randint(1, K, y.shape, device=y.device)
        return (y + shift) % K
    if mode == "least":
        return logits.argmin(dim=1)
    raise ValueError(mode)


@torch.enable_grad()
def pgd_linf_masked(
    model, x, y, mask, eps, alpha, steps,
    random_start=True, targeted=False, target=None
):
    """Targeted or untargeted L-infinity PGD with a fixed spatial mask.

    Args:
        model (nn.Module): Classifier in evaluation mode.
        x (Tensor): Clean images, shape (B, C, H, W), in [0, 1].
        y (Tensor): True labels, shape (B,).
        mask (Tensor): Boolean spatial mask, shape (B, 1, H, W).
                       True indicates a pixel that can be modified.
                       The same mask is shared across all RGB channels.
        eps (float): Maximum perturbation magnitude per channel.
        alpha (float): PGD step size.
        steps (int): Number of PGD iterations.
        random_start (bool): Initialize randomly within the allowed region.
        targeted (bool): Whether to perform a targeted attack.
        target (Tensor): Target labels for the targeted attack.

    Returns:
        Tensor: Adversarial images with perturbations restricted
                to the selected spatial pixels.
    """
    x = x.clone().detach()
    x_adv = x.clone()

    # Validate the spatial mask
    if mask.dtype != torch.bool:
        raise ValueError("Mask must be boolean.")

    if mask.shape != (x.size(0), 1, x.size(2), x.size(3)):
        raise ValueError("Mask must have shape (B, 1, H, W).")

    if targeted and target is None:
        raise ValueError("Target labels are required for targeted PGD.")

    # Share the same spatial mask across RGB channels
    mask = mask.to(x.device).expand_as(x)

    # 1. Random initialization inside the mask only
    if random_start:
        delta = torch.empty_like(x).uniform_(-eps, eps)
        delta = delta * mask
        x_adv = (x + delta).clamp(0, 1)

    # 2. PGD iterations
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)

        # Targeted or untargeted objective
        if targeted:
            cost = -F.cross_entropy(
                logits, target, reduction="sum"
            )
        else:
            cost = F.cross_entropy(
                logits, y, reduction="sum"
            )

        (grad,) = torch.autograd.grad(cost, x_adv)

        with torch.no_grad():

            # 3. Update only selected pixels
            x_adv = x_adv + alpha * grad.sign() * mask

            # 4. Project onto the L-infinity ball
            delta = (x_adv - x).clamp(-eps, eps)

            # 5. Enforce the spatial mask
            delta = delta * mask

            # 6. Keep image values in the valid range
            x_adv = (x + delta).clamp(0, 1)

            # Guarantee exact preservation outside the mask
            x_adv = torch.where(mask, x_adv, x)

    return x_adv.detach()


# Part A: validation of externally prepared fixed-mask evaluation batches.
@torch.no_grad()
def validate_masked_batch(x_clean, x_eval, mask, k, eps=2 / 255):
    """Check CIFAR-10 shapes, RGB-shared support, range and per-channel budget.

    All tensors must be on the same device. The mask is boolean (N,1,32,32)
    and selects exactly k spatial pixels per image. Outside it, RGB values
    must equal the clean image exactly. Only the L-infinity bound receives
    a one-machine-epsilon allowance for floating-point rounding.
    Returns the maximum absolute change as a Python float.
    """
    import math
    if not isinstance(k, int) or not 1 <= k <= 1024:
        raise ValueError("k must be an integer in [1, 1024].")
    if not math.isfinite(eps) or not 0 <= eps <= 2 / 255:
        raise ValueError("Part A requires 0 <= eps <= 2/255.")
    if not all(isinstance(t, torch.Tensor) for t in (x_clean, x_eval, mask)):
        raise TypeError("Images and mask must be tensors.")
    if x_clean.ndim != 4 or x_clean.shape[1:] != (3, 32, 32) or len(x_clean) == 0:
        raise ValueError("Expected a nonempty clean batch (N,3,32,32).")
    if x_eval.shape != x_clean.shape or x_eval.dtype != x_clean.dtype:
        raise ValueError("Clean and evaluation images must match shape and dtype.")
    if x_clean.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use float32 or float64 images in [0,1].")
    if x_eval.device != x_clean.device or mask.device != x_clean.device:
        raise ValueError("All tensors must be on the same device.")
    if mask.dtype != torch.bool or mask.shape != (len(x_clean), 1, 32, 32):
        raise ValueError("Expected a boolean spatial mask (N,1,32,32).")
    if not (mask.flatten(1).sum(1) == k).all().item():
        raise ValueError(f"Every image must have exactly {k} selected pixels.")
    for name, images in (("clean", x_clean), ("evaluation", x_eval)):
        if not (torch.isfinite(images) & (images >= 0) & (images <= 1)).all().item():
            raise ValueError(f"{name} images contain nonfinite or out-of-range values.")
    # Expand a single spatial mask to all three channels; never sample per channel.
    rgb_mask = mask.expand_as(x_clean)
    if ((x_eval != x_clean) & ~rgb_mask).any().item():
        raise ValueError("At least one RGB value changed outside the mask.")
    delta = (x_eval - x_clean).abs()
    tol = torch.finfo(x_clean.dtype).eps
    if (delta > eps + tol).any().item():
        raise ValueError("At least one RGB value exceeds the L-infinity budget.")
    return delta.max().item()


@torch.no_grad()
def validate_prepared_batch(x_clean, clean_ids, record, mask, k, eps=2 / 255):
    """Validate producer-supplied IDs and images, returning the validated tensor.

    record = {"ids": LongTensor(N), "images": FloatTensor(N,3,32,32)}.
    IDs must originate from the producer and follow its actual output order.
    No sorting, relabeling, clipping or repairing is performed. Saved CPU
    tensors are moved to the clean batch's device without changing dtype.
    """
    if not isinstance(record, dict) or not {"ids", "images"} <= record.keys():
        raise ValueError("Prepared record requires producer-supplied ids and images.")
    ids, images = record["ids"], record["images"]
    if not isinstance(clean_ids, torch.Tensor) or clean_ids.dtype != torch.long:
        raise TypeError("Clean IDs must be a LongTensor.")
    if clean_ids.shape != (len(x_clean),) or clean_ids.unique().numel() != len(x_clean):
        raise ValueError("Clean IDs must be unique and match the batch length.")
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long:
        raise TypeError("Producer IDs must be a LongTensor.")
    if ids.shape != clean_ids.shape or not torch.equal(ids.cpu(), clean_ids.cpu()):
        raise ValueError("Prepared IDs are missing, duplicated or out of clean-image order.")
    if not isinstance(images, torch.Tensor):
        raise TypeError("Prepared images must be a tensor.")
    images = images.detach().to(x_clean.device)
    validate_masked_batch(x_clean, images, mask, k, eps)
    return images