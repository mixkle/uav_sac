"""Rebuild the five-method N3-Dropped comparison from saved blind-test shards."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

PROPOSED = "M2-N3-DroppedNeighborAdj"
GAUSSIAN = "N3-Dropped-Gaussian"
BOOTSTRAP_SEED = 950001

def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.linewidth": .65, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": .65, "ytick.major.width": .65, "lines.linewidth": 1.55,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=450)
    plt.close(fig)


def series(raw, lock, group):
    rows = []
    for action in lock["action_seeds"]:
        directory = raw / group / "test/best" / str(action)
        with (directory / "provenance.json").open() as f:
            provenance = json.load(f)
        check = lock["runs"][group]["best"]
        if any(provenance[k] != check[k] for k in ("env_steps", "sha256")) or (
            provenance["run_id"], provenance["kind"], provenance["split"],
            provenance["action_seed"], provenance["scene_seeds"]
        ) != (group, "best", "test", action, lock["scenes"]):
            raise ValueError(f"Trace provenance does not match blind lock: {directory}")
        with np.load(directory / "step_metrics.npz", allow_pickle=False) as data:
            if data["scene_seeds"].tolist() != lock["scenes"]:
                raise ValueError(f"Unpaired scene order: {directory}")
            indexes = [data["names"].tolist().index(k) for k in ("coverage", "throughput_bps")]
            x = data["metrics"][:, :, indexes].astype(np.float64)
            if x.shape != (len(lock["scenes"]), 400, 2) or not np.isfinite(x).all():
                raise ValueError(f"Unexpected metric shape or nonfinite values: {directory}")
            rows.append(x * [100, 1e-6])
    return np.mean(rows, axis=0)


def summarize(x, weights):
    mean = x.mean(axis=0)
    boot = (weights @ x.reshape(len(x), -1)).reshape((-1,) + mean.shape)
    return mean, *np.quantile(boot, [.025, .975], axis=0)


def panel(ax, label, title, ymax, step, ylabel):
    ax.set_title(f"({label}) {title}", pad=6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

IPPO = 'N3-Dropped-IPPO'
GREEDY = 'N3-Dropped-CentralizedGreedy'
HEURISTIC = 'N3-Dropped-Heuristic'
METHODS = (
    (PROPOSED, 'Proposed', 'best', '#1765A3', '-'),
    (GAUSSIAN, 'Gaussian MAPPO', 'best', '#B45413', (0, (5, 2))),
    (IPPO, 'Gaussian IPPO', 'best', '#008467', (0, (2.4, 1.5))),
    (HEURISTIC, 'Heuristic Deployment', 'fixed', '#747474', (0, (1, 2))),
    (GREEDY, 'Centralized Greedy', 'best', '#242424', (0, (6, 2, 1, 2))),
)


def added_series(root, group, kind, lock, expected_hashes):
    rows, checkpoint_identity = [], None
    for action in lock['action_seeds']:
        folder = root / group / 'test' / kind / str(action)
        p = json.loads((folder / 'provenance.json').read_text())
        identity = (p['sha256'], p['env_steps'])
        if (not (folder / 'complete.json').is_file()
            or (p['run_id'], p['checkpoint'], p['action_seed'], p['scene_seeds'])
                != (group, kind, action, lock['scenes'])
            or json.loads((folder / 'external_paths.json').read_text()) != expected_hashes
            or (checkpoint_identity is not None and identity != checkpoint_identity)):
            raise ValueError(f'Inconsistent blind test provenance: {folder}')
        checkpoint_identity = identity
        with np.load(folder / 'step_metrics.npz', allow_pickle=False) as z:
            if z['scene_seeds'].tolist() != lock['scenes']:
                raise ValueError(f'Unexpected scene order: {folder}')
            cols = [z['names'].tolist().index(name) for name in ('coverage', 'throughput_bps')]
            x = z['metrics'][..., cols].astype(np.float64) * [100, 1e-6]
        if x.shape != (len(lock['scenes']), 400, 2) or not np.isfinite(x).all():
            raise ValueError(f'Unexpected metric data: {folder}')
        rows.append(x)
    if group == HEURISTIC and not all(np.array_equal(x, rows[0]) for x in rows):
        raise ValueError('The fixed heuristic depends on the action seed')
    return np.mean(rows, axis=0)


def plot(source, result):
    lock = json.loads((source / 'blind_lock.json').read_text())
    ext = json.loads((source / 'external_pairing.json').read_text())
    if lock['scenes'] != list(range(920000, 920100)) or lock['action_seeds'] != [992001, 992002, 992003]:
        raise ValueError('Unexpected blind test')
    values = {g: series(source, lock, g) if g in (PROPOSED, GAUSSIAN)
              else added_series(result, g, k, lock, ext) for g, _, k, _, _ in METHODS}
    n = len(lock['scenes'])
    choices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(2000, n))
    weights = np.array([np.bincount(row, minlength=n) / n for row in choices])
    curves = {g: summarize(x, weights) for g, x in values.items()}
    late = {g: summarize(x[:, -100:].mean(axis=1), weights) for g, x in values.items()}
    output = result / 'figures'
    output.mkdir(exist_ok=True)
    (result / 'metrics').mkdir(exist_ok=True)
    style()
    ticks = np.arange(1, 401)
    labels, titles, limits, strides = ('Coverage (%)', 'Throughput (Mbps)'), ('Coverage ratio', 'Total throughput'), (100, 1200), (25, 300)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.04))
    fig.subplots_adjust(left=.091, right=.982, bottom=.31, top=.88, wspace=.34)
    for j, ax in enumerate(axs):
        panel(ax, 'ab'[j], titles[j], limits[j], strides[j], labels[j])
        ax.axvspan(301, 400, color='#E8EDF2', alpha=.65, zorder=0)
        for g, label, _, color, dash in METHODS:
            mean, lo, hi = curves[g]
            ax.fill_between(ticks, lo[:, j], hi[:, j], color=color, alpha=.11, linewidth=0)
            ax.plot(ticks, mean[:, j], color=color, linestyle=dash, label=label)
        ax.set(xlim=(1, 400), xticks=[1, 100, 200, 300, 400], xlabel='Time step')
    handles, labels_legend = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc='lower center', bbox_to_anchor=(.51, .025),
               frameon=False, ncol=3, handlelength=2.8, columnspacing=1.1)
    save(fig, output, 'five_method_performance')

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.92))
    fig.subplots_adjust(left=.087, right=.984, bottom=.27, top=.865, wspace=.33)
    short = ('Proposed', 'Gaussian\nMAPPO', 'Gaussian\nIPPO', 'Heuristic', 'Central\nGreedy')
    xloc = np.arange(len(METHODS))
    for j, ax in enumerate(axs):
        name = ('Last-100 coverage ratio', 'Last-100 throughput')[j]
        panel(ax, 'ab'[j], name, limits[j]*1.04, strides[j], labels[j])
        y, lo, hi = np.array([late[g] for g, *_ in METHODS])[:, :, j].T
        ax.bar(xloc, y, width=.67, color=[v[3] for v in METHODS], edgecolor='#303030', linewidth=.5)
        ax.errorbar(xloc, y, (y-lo, hi-y), fmt='none', ecolor='#242424', capsize=2.2, lw=.8)
        ax.set(xticks=xloc, xticklabels=short)
        ax.tick_params(axis='x', length=0)
        for x, m, h in zip(xloc, y, hi):
            ax.text(x, h+.02*limits[j], f'{m:.2f}' if j == 0 else f'{m:,.0f}', ha='center', fontsize=8)
    save(fig, output, 'five_method_last100')

    with (result / 'metrics' / 'five_method_time_series.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('run_id', 'checkpoint', 'step', 'coverage_pct', 'coverage_ci_low',
                         'coverage_ci_high', 'throughput_mbps', 'throughput_ci_low', 'throughput_ci_high'))
        for g, _, k, _, _ in METHODS:
            writer.writerows((g, k, t, m[0], lo[0], hi[0], m[1], lo[1], hi[1])
                             for t, m, lo, hi in zip(ticks, *curves[g]))
    with (result / 'metrics' / 'five_method_paired_windows.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('method', 'reference', 'window', 'metric', 'difference', 'ci_low', 'ci_high'))
        for i, (a, *_) in enumerate(METHODS):
            for b, *_ in METHODS[:i]:
                for window, start, end in [('first100', 0, 100), ('full', 0, 400), ('last100', 300, 400), ('final', 399, 400)]:
                    d = (values[a][:, start:end] - values[b][:, start:end]).mean(1)
                    for metric, vals in zip(('coverage_pp', 'throughput_mbps'), np.array(summarize(d, weights)).T):
                        writer.writerow((a, b, window, metric, *vals))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.results)


if __name__ == '__main__':
    main()
