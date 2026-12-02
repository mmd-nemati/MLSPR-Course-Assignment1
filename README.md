# Graded Assignment 1 - Sparse adversarial attacks

CIFAR-10, clean ResNet-18, shared RGB spatial masks, and an L-infinity bound of 2/255. This repository contains the graded-assignment notebook and the course's original source modules. The notebook covers **Part A**, **Part B V1**, and **Part B V2**; it retains the actual full-run results and representative mask plots.

The original source code was taken from the[ course's official repository](https://github.com/SU-Intelligent-systems-Lab/EE48012-58012-Security-Privacy-Robustness-ML/tree/main/lab-2).

## Files

- `mlspr-assignment1.ipynb`: complete graded-assignment workflow, with saved outputs.
- `attacks.py`: masked PGD and perturbation validation, alongside the original PGD functions.
- `gradcam.py`, `main.py`, `models/`, `utils.py`, `train.py`, `parameters.py`, `robust.py`, `features.py`: supplied course modules, unchanged.
- `report_figures.py`: helper to regenerate report-style charts and the three-image V1 mask comparison.
- `generate_v2_mask_figure.py`: optional notebook helper for the three-image V1/V2 visual comparison.
- `report_assets/figures/`: the exact existing PNGs supplied for the report.
- `report_assets/final_results/`: full-run comparison CSVs, configuration, and comparison figure from the completed run.

## Run locally

From the `lab-2` directory, with a suitable Python/PyTorch environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
jupyter lab mlspr-assignment1.ipynb
```

For GPU execution, use a PyTorch/torchvision build compatible with your CUDA installation. The course pins in `requirements.txt` are retained; the actual Kaggle run used torch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.1.3, matplotlib 3.10.0 and scikit-learn 1.6.1, as shown in the notebook. Exact results can vary with software and hardware.

**Checkpoint requirement:** the supplied source archive contains no trained weights or CIFAR-10 data. Place the original checkpoint at `checkpoints/resnet18_clean_seed0.pt` or set `MLSPR_CHECKPOINT` to its path before executing the notebook. The course loader downloads CIFAR-10 if necessary; alternatively provide the existing `data/` directory. For a new checkpoint, set `TRAIN_IF_MISSING = True` in the notebook or run:

```bash
python main.py --arch resnet18 --mode train --optimizer momentum --scheduler cosine --lr 0.1 --epochs 100
```

A newly trained model is not guaranteed to reproduce the saved ASRs. The preserved run uses the original checkpoint, with 9,482 correctly classified test images out of 10,000.

## Run on Kaggle

1. Upload this code in `lab-2` directory as a dataset (including the source modules and helpers), attach the original clean checkpoint/data if available, and import `mlspr-assignment1.ipynb`.
2. Enable a GPU. In the setup cell set `KAGGLE_SOURCE` to the mounted source directory containing `main.py` (or set the `MLSPR_SOURCE_DIR` environment variable). If the original weights are in a different dataset, set `MLSPR_CHECKPOINT` to that file's path. The setup copies the required source modules and existing data/checkpoints into `/kaggle/working/lab-2`.
3. Restart the kernel and run the notebook in order through section 5. Section 6 is optional and produces report-styled figures. Do not rerun the training cell with a different checkpoint if the goal is to reproduce the original results.

## Reproduce each report result

All cell numbers below are **one-based positions, including Markdown cells**, in the cleaned notebook. Section headings and function names also identify the relevant cells. The evaluation uses the sequential CIFAR-10 test loader at batch size 128. The two mask initializations use the same settings within each version.

| Report item | Notebook execution / command |
|---|---|
| Part A five-image Grad-CAM figure | Section 2, `plot_shared_masks` (cell 13), writes `part_a_gradcam_masks.png`. |
| Part A full ASR table | Section 2 full-cohort evaluation (cell 21). `rows` contains successes, denominators and ASRs for all eight conditions. |
| Part A ASR chart | Section 6 export cell (cell 49); or the CSV-only command below. |
| Part B V1 three-image figure | Section 3 first-batch sample and `plot_learned_masks` (cells 30–32); section 6 export cell (49) selects the first three images and the untargeted-256 and targeted-512 CAM conditions. |
| Part B V1 full ASR | Section 3 full V1 evaluation (cell 36), `part_b_asr_v1`. |
| Part B V2 full ASR and retention table | Section 4 full V2 evaluation (cell 43), `part_b_asr_v2` and `FINAL MASK RETENTION STATISTICS` in the cell output. |
| Part B comparison table and chart | Section 5 (cells 45–47) creates `final_comparison`, displays the comparison plot and saves `part_b_final_v2/` CSVs and ZIP. Section 6 export cell (49) generates the blue-grey report-style chart. |
| Optional V2 three-image figure | Section 6 final cell (51), `%run -i generate_v2_mask_figure.py`. Writes `part_b_masks_v2.png`. This is a regenerated illustration, not a saved mask from the full run. |

To regenerate just the two ASR charts without running the model:

```bash
python report_figures.py --csv report_assets/final_results/full_asr_comparison.csv --output-dir report_figures
```

The report's original exact PNG files are archived under `report_assets/figures/`. Regenerated plots contain the equivalent data and example selections, but may not be pixel-identical due to the plot formatting and environment. The report-export cells are intentionally unexecuted in the cleaned notebook; existing outputs are from the actual completed experiment, not fabricated results. The original saved progress text is retained; transient widgets without widget state were removed.

## Final experimental settings

- Part A: 20 fixed-mask PGD steps, step size `2.5 * (2/255) / 20`, cohort/mask seed 0.
- Part B V1: 20 joint mask/perturbation iterations (Adam score learning rate 0.1, cross-entropy) followed by 20 masked PGD steps. The global attack seed is 0.
- Part B V2: 20 joint iterations with Adam score learning rate 0.02, logit-margin objective and dense latent updates, followed by 20 masked PGD steps with cross-entropy. Warm-up and best-candidate tracking are disabled. The cohort seed is 0; per-batch attack seeds start at 123.
- Both versions use binary hard top-k masks shared across RGB, 256/512 pixels, and targeted label `(y + 1) % 10`. ASR is measured on the same clean-correct cohort, using the original dataset order.

Part B uses more gradient iterations than Part A. V2 was selected using 384 clean-correct test images, which are also included in the full-test ASR. The difference in original and revised attack seed policies is disclosed in the report. These comparisons should be interpreted accordingly.
