"""Match BA-Shapes motif deletions to background-edge deletions of equal size."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import degree

from sna.core.provenance import execution_metadata, protocol, sha256, verify_protocol_data, write_json
from sna.data.candidate_edges import extract_candidate_edges
from sna.evaluation.stats import paired_bootstrap_diff_ci
from train_gnn import load_run_model


def matched_deletions(candidates, motif_pairs, node, repeats, seed):
    """Sample without replacement within a draw. Reuse the draws across checkpoints."""
    motif = [pair for pair in candidates if pair in motif_pairs]
    background = [pair for pair in candidates if pair not in motif_pairs]
    direct = [pair for pair in background if node in pair]
    indirect = [pair for pair in background if node not in pair]
    n_direct = sum(node in pair for pair in motif)
    inventory = {
        'node_id': node, 'motif_edges': len(motif), 'motif_direct': n_direct,
        'background_edges': len(background), 'background_direct': len(direct),
    }
    pools = {
        'edge_count': ((background, len(motif)),),
        'edge_count_and_direct': ((direct, n_direct), (indirect, len(motif) - n_direct)),
    }
    controls = {}
    for design_index, (design, groups) in enumerate(pools.items()):
        reason = ''
        if not motif:
            reason = 'no_motif_edges'
        elif any(len(pool) < count for pool, count in groups):
            reason = 'insufficient_background_edges'
        inventory[design + '_exclusion'] = reason
        if reason:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, node, design_index]))
        controls[design] = [
            [pool[index] for pool, count in groups
             for index in rng.choice(len(pool), size=count, replace=False)]
            for _ in range(repeats)
        ]
    return motif, controls, inventory


def deletion_probabilities(model, x, edges, pair_codes, deletion_sets, node, target, batch_size):
    """Run independent graph copies in one forward. Return columns fixed and refreshed."""
    n = len(x)
    probabilities = []
    for start in range(0, len(deletion_sets), batch_size):
        batch = deletion_sets[start:start + batch_size]
        offset = torch.arange(len(batch)) * n
        masks = torch.stack([
            ~torch.isin(pair_codes, torch.tensor([u * n + v for u, v in pairs], dtype=torch.long))
            for pairs in batch
        ])
        retained = (edges[:, None, :] + offset[None, :, None])[:, masks]
        fixed = x.repeat(len(batch), 1)
        refreshed = fixed.clone()
        refreshed[:, 0] = degree(retained[0], len(fixed), dtype=x.dtype)
        refreshed[:, 1] = refreshed[:, 0].sqrt()
        combined = model(torch.cat([fixed, refreshed], dim=0),
                         torch.cat([retained, retained + len(fixed)], dim=1))
        at_node = node + offset
        probs = combined[torch.cat([at_node, at_node + len(fixed)])].softmax(-1)[:, target]
        probabilities.append(probs.reshape(2, -1).T.to(torch.float64).numpy())
    return np.concatenate(probabilities)


def summarize(results, settings):
    strict_nodes = results.loc[results.design.eq('edge_count_and_direct'), 'node_id']
    cohorts = {
        'all_matched': pd.Series(True, index=results.index),
        'eligible_for_both_designs': results.node_id.isin(strict_nodes),
        'conflict': results['conflict'].eq(True).fillna(False),
        'no_conflict': results['conflict'].eq(False).fillna(False),
        'p_original_ge_0.99': results['original_probability'] >= .99,
        'p_original_lt_0.99': results['original_probability'] < .99,
    }
    rows = []
    for design, design_data in results.groupby('design'):
        for scope, group in [('all', design_data), *design_data.groupby('gnn_seed')]:
            for cohort, mask in cohorts.items():
                selected = group.loc[mask[group.index]]
                for features in ('fixed', 'refreshed'):
                    columns = ['motif_drop_' + features, 'control_mean_drop_' + features]
                    by_node = selected.groupby('node_id')[columns].mean()
                    estimate = paired_bootstrap_diff_ci(*by_node.to_numpy().T, **settings)
                    rows.append({
                        'design': design, 'gnn_seed': scope, 'cohort': cohort,
                        'features': features, 'n_node_checkpoint': len(selected),
                        'mean_motif_drop': by_node[columns[0]].mean(),
                        'mean_control_drop': by_node[columns[1]].mean(),
                        **estimate,
                    })
    return pd.DataFrame(rows)


def measure(args):
    spec = protocol()
    torch.set_num_threads(spec['torch_threads'])
    torch.use_deterministic_algorithms(True)
    data_hash = verify_protocol_data('bashapes', args.data)
    data = torch.load(args.data, map_location='cpu', weights_only=True)
    nodes = json.loads(args.nodes.read_text())
    node_ids = nodes['nodes']
    if (nodes['data_sha256'] != data_hash or not data['test_mask'][node_ids].all()
            or len(set(node_ids)) != len(node_ids)):
        raise ValueError('Expected unique test nodes from the archived BA-Shapes dataset')
    x, edges = data['x'], data['edge_index']
    original_degree = degree(edges[0], len(x), dtype=x.dtype)
    if not (torch.equal(x[:, 0], original_degree)
            and torch.allclose(x[:, 1], original_degree.sqrt(), rtol=0, atol=1e-6)):
        raise ValueError('Expected raw node degree and square-root degree in the first two columns')
    pair_codes = edges.min(0).values * len(x) + edges.max(0).values
    motif_codes = set(pair_codes[data['gt_edge_mask']].tolist())
    motif_pairs = {divmod(code, len(x)) for code in motif_codes}
    designs, inventory = {}, []
    for node in node_ids:
        candidates = extract_candidate_edges(edges, node, num_nodes=len(x)).candidate_pairs
        motif, controls, row = matched_deletions(candidates, motif_pairs, node, args.repeats, args.seed)
        inventory.append(row)
        if controls:
            designs[node] = (motif, controls)
    if not designs:
        raise ValueError('No eligible matched deletions')

    selection_path = args.checkpoints / 'selection.json'
    seeds = json.loads(selection_path.read_text())['selected_seeds']
    cohort = pd.read_csv(args.cohorts).set_index(['gnn_seed', 'node_id'])
    if not cohort.index.is_unique:
        raise ValueError('Expected one cohort record per node and checkpoint')
    rows, checkpoints = [], {}
    with torch.inference_mode():
        for gnn_seed in seeds:
            path = args.checkpoints / f'gcn_s{gnn_seed}.pt'
            digest = sha256(path)
            if digest != json.loads(path.with_suffix('.json').read_text())['checkpoint_sha256']:
                raise ValueError(f'Checkpoint hash mismatch for {path}')
            labels = cohort.loc[gnn_seed].loc[node_ids]
            if not labels.checkpoint_sha256.eq(digest).all():
                raise ValueError(f'Cohort checkpoint hash mismatch for seed {gnn_seed}')
            model, prediction, _ = load_run_model(path, data, args.data)
            checkpoints[path.name] = digest
            original = model(x, edges).softmax(-1)
            for node, (motif, controls) in designs.items():
                target = int(prediction[node])
                base = float(original[node, target])
                motif_drop = base - deletion_probabilities(
                    model, x, edges, pair_codes, [motif], node, target, args.batch_size)[0]
                for design, draws in controls.items():
                    drop = base - deletion_probabilities(
                        model, x, edges, pair_codes, draws, node, target, args.batch_size)
                    row = {
                        'node_id': node, 'gnn_seed': gnn_seed, 'checkpoint_sha256': digest,
                        'target_class': target, 'original_probability': base, 'design': design,
                        'conflict': labels.at[node, 'conflict'] if pd.notna(labels.at[node, 'auc_winners']) else pd.NA,
                    }
                    for index, features in enumerate(('fixed', 'refreshed')):
                        row['motif_drop_' + features] = motif_drop[index]
                        row['control_mean_drop_' + features] = drop[:, index].mean()
                        row['control_sd_drop_' + features] = drop[:, index].std(ddof=1)
                    rows.append(row)
            print(f'BA-Shapes seed {gnn_seed}: evaluated {len(designs)} matched nodes', flush=True)

    results = pd.DataFrame(rows)
    settings = {'n_boot': spec['statistics']['bootstrap']['repeats'],
                'confidence': spec['statistics']['bootstrap']['confidence'], 'seed': args.seed}
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {'by_node_checkpoint.csv': results, 'eligibility.csv': pd.DataFrame(inventory),
              'summary.csv': summarize(results, settings)}
    for name, table in tables.items():
        table.to_csv(args.out / name, index=False)
    write_json(args.out / 'manifest.json', {
        **execution_metadata(), 'torch_threads': torch.get_num_threads(),
        'inputs': {'data': data_hash, 'nodes': sha256(args.nodes), 'cohorts': sha256(args.cohorts),
                   'selection': sha256(selection_path), 'checkpoints': checkpoints},
        'control_draws': args.repeats, 'sampling_seed': args.seed,
        'sampling': 'Uniform without replacement within draws; independent draws reused across checkpoints',
        'bootstrap': {**settings, 'unit': 'node', 'aggregation': 'average checkpoints within node'},
        'outputs': {name: sha256(args.out / name) for name in tables},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('results/data/bashapes/data.pt'))
    parser.add_argument('--nodes', type=Path, default=Path('data/bashapes/test_nodes.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('results/checkpoints/bashapes'))
    parser.add_argument('--cohorts', type=Path,
                        default=Path('results/analysis/a3_final/a3_1_node_conflicts.csv'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.repeats < 2 or args.seed < 0 or args.batch_size < 1:
        parser.error('Expected repeats >= 2, seed >= 0, and batch-size >= 1')
    measure(args)


if __name__ == '__main__':
    main()
