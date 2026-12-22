"""Export paper figures and the numeric tables used to draw them."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sna.core.provenance import execution_metadata, sha256, write_json
from sna.evaluation.stats import paired_bootstrap_diff_ci
from summarize_main_results import per_node_means


DATASETS = {'bashapes': 'BA-Shapes', 'cora': 'Cora'}
LABELS = {'saliency': 'Saliency', 'gnnexplainer': 'GNNExplainer', 'pgexplainer': 'PGExplainer',
          'nearest_first': 'Nearest-First', 'random': 'Random'}
COLORS = dict(zip(LABELS, ['#6f4289', '#17628c', '#bd531d', '#168075', '#5d6a77']))
DROP_COMPARISONS = {
    'bashapes': [('nearest_first', 'gnnexplainer'), ('nearest_first', 'saliency')],
    'cora': [('gnnexplainer', 'saliency'), ('pgexplainer', 'random')],
}


def read_metrics(eval_root):
    frames = {}
    for dataset in DATASETS:
        path = eval_root / f'{dataset}_test' / 'metrics.csv'
        data = pd.read_csv(path)
        if set(data['dataset']) != {dataset}:
            raise ValueError(f'Unexpected dataset in {path}')
        frames[dataset] = data.loc[data.status.eq('success')]
    return frames


def write_figure(fig, out, name):
    for extension in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{extension}', dpi=240, bbox_inches='tight')
    plt.close(fig)


def style(ax, axis='x'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=axis, color='#dde3e8', lw=.7)
    ax.set_axisbelow(True)


def paired_drop(frames, out):
    rows = []
    for dataset, pairs in DROP_COMPARISONS.items():
        main_budget = frames[dataset].loc[lambda df: df.budget.eq(5)]
        node_values = per_node_means(main_budget, 'fid_drop').unstack('method')
        for a, b in pairs:
            rows.append({'dataset': dataset, 'method_a': a, 'method_b': b,
                         **paired_bootstrap_diff_ci(node_values[a], node_values[b])})
    table = pd.DataFrame(rows)
    table.to_csv(out / 'paired_drop_at_5.csv', index=False)
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.0), sharex=True, layout='constrained')
    for (dataset, label), ax in zip(DATASETS.items(), axes):
        subset = table[table.dataset.eq(dataset)]
        for y, row in enumerate(subset.itertuples()):
            ax.hlines(y, row.ci_low, row.ci_high, color=COLORS[row.method_a], lw=2)
            ax.scatter(row.estimate, y, color=COLORS[row.method_a], zorder=3)
        ax.axvline(0, color='#34414f', ls='--', lw=1)
        ax.set_yticks(range(len(subset)), [f'{LABELS[a]} − {LABELS[b]}'
                                         for a, b in zip(subset.method_a, subset.method_b)])
        ax.set_ylim(len(subset)-.5, -.5)
        ax.set_title(label, loc='left', fontweight='bold')
        style(ax)
    axes[-1].set_xlabel('Paired difference in Drop@5 (95% node-bootstrap CI)')
    write_figure(fig, out, 'paired_drop_at_5')


def drop_by_budget(frames, out):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), layout='constrained', sharey=True)
    for (dataset, label), ax in zip(DATASETS.items(), axes):
        by_seed = (frames[dataset].groupby(['method', 'budget', 'g', 'node_id']).fid_drop.mean()
                   .groupby(level=['method', 'budget', 'g']).mean().rename('mean').reset_index())
        by_seed.insert(0, 'dataset', dataset)
        rows.append(by_seed)
        for method, method_label in LABELS.items():
            series = by_seed[by_seed.method.eq(method)]
            if series.empty:
                raise ValueError(f'Missing {method} for {dataset}')
            for _, checkpoint in series.groupby('g'):
                ax.plot(checkpoint.budget, checkpoint['mean'], color=COLORS[method], alpha=.24, lw=.8)
            average = series.groupby('budget')['mean'].mean()
            ax.plot(average.index, average, 'o-', color=COLORS[method], label=method_label)
        ax.set_xticks([1, 3, 5, 10])
        ax.set_xlabel('Top-k budget')
        ax.set_title(label, loc='left', fontweight='bold')
        style(ax, 'y')
    axes[0].set_ylabel('Fidelity Drop')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=5, fontsize=9)
    fig.suptitle('Fidelity across budgets and checkpoints', fontweight='bold')
    pd.concat(rows, ignore_index=True).to_csv(out / 'drop_by_budget_and_checkpoint.csv', index=False)
    write_figure(fig, out, 'drop_by_budget_and_checkpoint')


def within_between(path, out):
    frame = pd.read_csv(path)
    frame = frame[frame.budget.eq(5) & frame.metric.eq('kappa')
                  & frame.comparison.isin(['Delta_A', 'Delta_B'])]
    frame.to_csv(out / 'within_between_at_5.csv', index=False)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.0), layout='constrained', sharex='col',
                             gridspec_kw={'width_ratios': [1.1, 1]})
    for (dataset, label), (levels, differences) in zip(DATASETS.items(), axes):
        pairs = list(frame[frame.dataset.eq(dataset)].groupby('pair', sort=False))
        if len(pairs) != 3:
            raise ValueError(f'Expected all three A2 explainer pairs for {dataset}')
        pair_labels = []
        for y, (pair, entries) in enumerate(pairs):
            a, b = pair.split(' vs ')
            pair_labels.append(f'{LABELS[a]} / {LABELS[b]}')
            first, second = entries.set_index('comparison').loc[['Delta_A', 'Delta_B']].itertuples()
            if not np.isclose(first.D_between, second.D_between):
                raise ValueError(f'A2 between values differ for {dataset}/{pair}')
            vals = [first.mean_a, first.D_between, second.mean_a]
            levels.hlines(y, min(vals), max(vals), color='#627383', lw=1)
            for value, color, marker in zip(vals, ['#17628c', '#303741', '#bd531d'], ['o', 'D', 's']):
                levels.scatter(value, y, color=color, marker=marker, s=30, zorder=3)
            for offset, row, color, marker in [(-.13, first, '#17628c', 'o'),
                                               (.13, second, '#bd531d', 's')]:
                differences.hlines(y + offset, row.ci_low, row.ci_high, color=color, lw=1.8)
                differences.scatter(row.mean_diff, y + offset, color=color, marker=marker, s=27, zorder=3)
        levels.set_yticks(range(3), pair_labels)
        differences.set_yticks([])
        for ax in (levels, differences):
            ax.set_ylim(2.5, -.5)
            ax.axvline(0, color='#627383', ls='--', lw=.9)
            style(ax)
        levels.set_title(label, loc='left', fontweight='bold')
    axes[-1, 0].set_xlabel('κ@5   ● Within A   ◆ Between   ■ Within B')
    axes[-1, 1].set_xlabel('Within − between (95% node-bootstrap CI)')
    write_figure(fig, out, 'within_between_at_5')


def t2_controls(path, out):
    frame = pd.read_csv(path)
    frame = frame.loc[frame.cohort.eq('all_matched') & frame.gnn_seed.astype(str).eq('all')].copy()
    labels = {'edge_count': 'Equal edge count', 'edge_count_and_direct': 'Equal edge count and 1-hop count'}
    frame.to_csv(out / 't2_matched_deletions.csv', index=False)
    fig, ax = plt.subplots(figsize=(8.8, 3), layout='constrained')
    for y, row in enumerate(frame.itertuples()):
        color = '#17628c' if row.features == 'fixed' else '#bd531d'
        ax.hlines(y, row.ci_low, row.ci_high, color=color, lw=2)
        ax.scatter(row.estimate, y, color=color, zorder=3)
    ax.set_yticks(range(len(frame)), [f'{labels[r.design]} · {r.features} (n={r.n})'
                                     for r in frame.itertuples()])
    ax.invert_yaxis()
    ax.axvline(0, color='#34414f', ls='--', lw=1)
    ax.set_xlabel('Motif Drop − matched background Drop (95% node-bootstrap CI)')
    ax.set_title('BA-Shapes · Matched edge deletions', loc='left', fontweight='bold')
    style(ax)
    write_figure(fig, out, 't2_matched_deletions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-root', type=Path, default=Path('results/eval'))
    parser.add_argument('--a2', type=Path, default=Path('results/analysis/a2/a2_2_between.csv'))
    parser.add_argument('--t2-summary', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.labelcolor': '#27313b'})
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_metrics(args.eval_root)
    paired_drop(frames, args.out)
    drop_by_budget(frames, args.out)
    within_between(args.a2, args.out)
    inputs = [args.eval_root / f'{dataset}_test' / 'metrics.csv' for dataset in DATASETS] + [args.a2]
    if args.t2_summary:
        t2_controls(args.t2_summary, args.out)
        inputs.append(args.t2_summary)
    outputs = ['paired_drop_at_5', 'drop_by_budget_and_checkpoint', 'within_between_at_5']
    if args.t2_summary:
        outputs.append('t2_matched_deletions')
    write_json(args.out / 'manifest.json', {
        **execution_metadata(), 'matplotlib': matplotlib.__version__,
        'inputs': {str(path): sha256(path) for path in inputs},
        'outputs': {f'{name}.{ext}': sha256(args.out / f'{name}.{ext}')
                    for name in outputs for ext in ('csv', 'pdf', 'png')},
    })


if __name__ == '__main__':
    main()
