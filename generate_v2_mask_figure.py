# Paste this entire cell at the end of the completed notebook.
# Generates the optional V1/V2 visual comparison for the report, without
# rerunning the full test set or changing any model parameters or ASR results.
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import FileLink


def export_v2_mask_comparison():
    """Export three clean images with initial, V1 and V2 CAM masks.

    Use the first full clean-correct batch, as in the saved full run, and
    keep its entire batch shape during learning for consistent RNG use.
    The optional figure covers the untargeted 256-pixel condition.
    """
    model.eval()
    objective, k, init = "untargeted", 256, "gradcam"
    key = (objective, k, init)
    cohort = iter_part_a_cohort(model, test_loader, device, seed=0)
    try:
        ids, x, y, masks = next(cohort)
    finally:
        cohort.close()
    assert len(y) >= 3
    initial = masks[k][init]
    args = dict(model=model, y=y, initial_mask=initial, k=k,
                eps=2/255, alpha=2.5*(2/255)/20, mask_steps=20,
                targeted=False, target=None)
    # The original notebook's saved first-batch V1 sample, when available.
    old = globals().get("learned_sample")
    if isinstance(old, dict) and key in old:
        record = old[key]
        assert torch.equal(record["ids"].cpu(), ids.cpu())
        mask_v1 = record["mask"].to(x.device)
        print("Using the saved V1 smoke-test mask.")
    else:
        # Regenerate an illustrative V1 sample if the old Python state is gone.
        original = globals().get("learn_spatial_mask_v1", learn_spatial_mask)
        mask_v1 = seeded_call(original, x=x, seed=0, mask_lr=0.1, **args)
        print("Regenerated V1 example (not the previously saved smoke test).")
    print("Learning the V2 mask on the first clean-correct batch...")
    mask_v2 = seeded_call(
        learn_spatial_mask_revised, x=x, seed=123, mask_lr=0.02,
        warmup_steps=0, keep_best=False, dense_latent=True,
        loss_type="margin", **args
    )
    for m in [initial, mask_v1, mask_v2]:
        validate_masked_batch(x, x, m, k, 2/255)
    fig, axes = plt.subplots(3, 4, figsize=(8.4, 5.6))
    titles = ["Clean image", "Initial Grad-CAM", "V1 learned", "V2 learned"]
    for i in range(3):
        axes[i, 0].imshow(x[i].detach().cpu().permute(1, 2, 0), interpolation="nearest")
        for j, mask in enumerate([initial, mask_v1, mask_v2], start=1):
            axes[i, j].imshow(mask[i, 0].detach().cpu(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for j in range(4):
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=11, fontweight="bold", color="#203951", pad=5)
    fig.suptitle("Untargeted · 256 spatial pixels", color="#285980", fontweight="bold", fontsize=13)
    fig.subplots_adjust(left=.02, right=.98, top=.87, bottom=.02, wspace=.10, hspace=.07)
    out = Path("part_b_masks_v2.png")
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
    print("Dataset IDs:", ids[:3].tolist())
    print("Saved:", out.resolve())
    return out

v2_figure_path = export_v2_mask_comparison()
display(FileLink(str(v2_figure_path)))
