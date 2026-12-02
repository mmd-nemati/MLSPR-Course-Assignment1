"""Regenerate report-style ASR charts and representative mask illustrations."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

BLUE = '#2b587b'
LIGHT_BLUE = '#8baec3'
GRAY = '#ced6dd'
INK = '#20354b'
EDGE = '#758797'


def _format_axis(ax, title, upper):
    """Apply the shared blue-grey report chart style."""
    ax.set_title(title, color=INK, fontsize=16, fontweight='bold', pad=9)
    ax.set_ylim(0, upper)
    ax.set_yticks(np.arange(0, upper + 1, 20))
    ax.grid(axis='y', color='#dce2e7', linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(EDGE)
    ax.tick_params(length=0, labelsize=11, colors=INK)


def export_asr_charts(comparison, output_dir):
    """Save Part A and Part B charts using the eight-condition comparison table.

    The input is final_comparison or full_asr_comparison.csv read by pandas.
    Values are ASR percentages, not fractions. No model inference is needed.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = comparison.set_index(['Objective', 'Pixels', 'Initialization'])
    if not data.index.is_unique or len(data) != 8:
        raise ValueError('Expected eight unique attack conditions.')
    objectives = ('untargeted', 'targeted')
    budgets = (256, 512)
    methods = ('gradcam', 'random')
    upper = max(80, int(np.ceil((data[['Part A', 'Part B V1', 'Part B V2']].max().max() + 5) / 20) * 20))
    for part in ('a', 'b'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
        for ax, objective in zip(axes, objectives):
            _format_axis(ax, objective.capitalize(), upper)
            if part == 'a':
                positions = np.arange(2)
                width = .32
                for j, (init, label, color, hatch) in enumerate(zip(methods, ('Grad-CAM', 'Random'), (BLUE, GRAY), ('', '//'))):
                    values = [data.loc[(objective, k, init), 'Part A'] for k in budgets]
                    bars = ax.bar(positions + (j - .5) * .36, values, width,
                                  label=label, color=color, edgecolor=EDGE if hatch else '#244963', hatch=hatch)
                    ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=10, color=INK)
                ax.set_xticks(positions, ['25% (256)', '50% (512)'])
            else:
                positions = np.array([0, 1, 2.2, 3.2])
                width = .23
                series = [('Part A', 'Part A (fixed)', GRAY, '//'),
                          ('Part B V1', 'Part B V1', LIGHT_BLUE, ''),
                          ('Part B V2', 'Part B V2', BLUE, '')]
                for j, (column, label, color, hatch) in enumerate(series):
                    values = [data.loc[(objective, k, init), column] for k in budgets for init in methods]
                    bars = ax.bar(positions + (j - 1) * .25, values, width,
                                  label=label, color=color, edgecolor=EDGE if hatch else '#244963', hatch=hatch)
                    ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=8, color=INK)
                ax.set_xticks(positions, ['25%\nCAM', '25%\nRandom', '50%\nCAM', '50%\nRandom'])
        axes[0].set_ylabel('Attack success rate (%)', color=INK, fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=11)
        fig.subplots_adjust(left=.075, right=.99, bottom=.18, top=.76, wspace=.16)
        path = output_dir / f'part_{part}_asr.png'
        fig.savefig(path, dpi=240, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print('Saved:', path)


def export_report_figures(comparison, model, test_loader, device, learned_sample,
                          cohort_fn, part_a_plot_fn, x_clean, y_clean, cams,
                          masks_by_budget, output_dir):
    """Export all four report figures from the completed notebook state.

    The V1 examples use the first three clean-correct images and the same
    two conditions as the report. Original report PNGs are separately archived;
    these regenerated figures need not be pixel-identical to those images.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_asr_charts(comparison, output_dir)
    fig = part_a_plot_fn(x_clean, y_clean, cams, masks_by_budget)
    fig.savefig(output_dir / 'part_a_gradcam_masks.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    cohort = cohort_fn(model, test_loader, device, seed=0)
    try:
        ids, x, y, initial = next(cohort)
    finally:
        cohort.close()
    if len(y) < 3:
        raise ValueError('Need at least three clean-correct images.')
    conditions = [('untargeted', 256, 'gradcam'), ('targeted', 512, 'gradcam')]
    masks = []
    for objective, k, init in conditions:
        record = learned_sample[objective, k, init]
        if not torch.equal(ids.cpu(), record['ids'].cpu()):
            raise ValueError('V1 example IDs do not match the clean cohort.')
        masks.extend([initial[k][init], record['mask']])
    fig, axes = plt.subplots(3, 5, figsize=(10, 5.8))
    titles = ['Clean image', 'Initial CAM', 'V1 learned', 'Initial CAM', 'V1 learned']
    for i, row in enumerate(axes):
        row[0].imshow(x[i].detach().cpu().permute(1, 2, 0), interpolation='nearest')
        for j, mask in enumerate(masks, 1):
            row[j].imshow(mask[i, 0].detach().cpu(), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        for j, ax in enumerate(row):
            ax.axis('off')
            if i == 0:
                ax.set_title(titles[j], fontsize=10, fontweight='bold', color=INK)
    fig.text(.40, .97, 'Untargeted · 256 pixels', ha='center', color=BLUE, fontweight='bold')
    fig.text(.80, .97, 'Targeted · 512 pixels', ha='center', color=BLUE, fontweight='bold')
    fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.02, wspace=.08, hspace=.06)
    fig.savefig(output_dir / 'part_b_masks_v1.png', dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', output_dir / 'part_a_gradcam_masks.png')
    print('Saved:', output_dir / 'part_b_masks_v1.png')


def main():
    """Regenerate the two ASR charts from a saved result CSV without a GPU."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--output-dir', default=Path('report_figures'), type=Path)
    args = parser.parse_args()
    export_asr_charts(pd.read_csv(args.csv), args.output_dir)


if __name__ == '__main__':
    main()
