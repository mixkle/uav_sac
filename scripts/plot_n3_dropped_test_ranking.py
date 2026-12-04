"""Plot the held-out coverage and throughput rankings from the saved paired test."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from n3_paper_runtime import PAPER_REFERENCE
from uav_research.plotting import save_figure, style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    args = parser.parse_args()
    with (args.evaluation / 'metrics/unified_best_last.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    style()
    for kind in ('best', 'last'):
        results = [r for r in rows if r['split'] == 'test' and r['checkpoint'] == kind]
        results.sort(key=lambda r: float(r['last100_coverage']), reverse=True)
        if not results:
            continue
        labels = ['N3-Dropped (proposed)' if r['run_id'] == PAPER_REFERENCE
                  else r['run_id'].removeprefix('N3-Dropped-') for r in results]
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.8, 4.5))
        specs = [('last100_coverage', 100, 'Coverage (%)'),
                 ('last100_throughput_mbps', 1, 'Throughput (Mbps)'),
                 ('last100_coverage_std_pp', 1, 'Coverage SD (percentage points)')]
        for ax, (metric, scale, xlabel) in zip(axes, specs):
            for i, row in enumerate(results):
                x, lo, hi = (float(row[metric + s]) * scale for s in ('', '_ci_low', '_ci_high'))
                proposed = row['run_id'] == PAPER_REFERENCE
                ax.errorbar(x, i, xerr=[[max(0., x - lo)], [max(0., hi - x)]], capsize=3,
                            fmt='D' if proposed else 'o', color='#00865E' if proposed else '#0072B2')
            ax.set(xlabel=xlabel)
            ax.grid(axis='x', alpha=.25)
        axes[0].set_yticks(np.arange(len(labels)), labels)
        axes[0].invert_yaxis()
        fig.suptitle(f'{kind.capitalize()} checkpoints · steps 301–400 · 95% scene bootstrap intervals')
        save_figure(fig, args.evaluation / 'figures', f'{kind}_late_ranking')


if __name__ == '__main__':
    main()
