"""Orchestrate the final protocol, or smoke-test the complete data-to-metric path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import pandas as pd
import torch

from make_node_lists import select_nodes
from prepare_datasets import prepare
from train_gnn import load_run_model, train_dataset
from sna.core.config import PROJECT_ROOT, load_yaml_config
from sna.core.provenance import execution_metadata, protocol, sha256, write_json
from sna.core.seed import set_global_seed
from sna.data.candidate_edges import extract_candidate_edges
from sna.evaluation.core import fidelity_selected, ground_truth_metrics, rank_edges, validate_scores
from sna.explainers.pgexplainer import PGExplainerModel
from sna.explainers.registry import get_explainer


def smoke_dataset(dataset, data_root, output, spec):
    seed = spec['fixed_gnn_seed']
    checkpoint_root = output / 'checkpoints'
    train_dataset(dataset, data_root, checkpoint_root, [seed], epochs=2)
    checkpoint = checkpoint_root / dataset / f'gcn_s{seed}.pt'
    checkpoint_hash = sha256(checkpoint)
    data_path = data_root / dataset / 'data.pt'
    data = torch.load(data_path, weights_only=True, map_location='cpu')
    model, prediction, _ = load_run_model(checkpoint, data, data_path)
    node_ids = select_nodes(dataset, data, spec['datasets'][dataset])
    candidates = {}
    for node in node_ids:
        candidate = extract_candidate_edges(data['edge_index'], node, num_nodes=len(prediction))
        if candidate.num_candidate_edges:
            candidates[node] = candidate
        if len(candidates) == 5:
            break
    if len(candidates) != 5:
        raise ValueError(f'{dataset}: fewer than five test nodes with eligible edges')
    chosen = output / dataset / 'test_nodes.json'
    write_json(chosen, {'dataset': dataset, 'nodes': list(candidates), 'data_sha256': sha256(data_path)})

    configs = load_yaml_config(PROJECT_ROOT / f'configs/datasets/{dataset}.yaml')['explainers']
    set_global_seed(0)
    pg = PGExplainerModel(model=model, device=torch.device('cpu'))
    pg.train_on_graph(data, **{**configs['pgexplainer'], 'epochs': 1, 'seed': 0})

    rows = []
    for method in spec['methods']:
        explainer = get_explainer(method, **({'trained_model': pg} if method == 'pgexplainer' else {}))
        method_cfg = {**configs[method], 'epochs': 2}
        if method == 'gnnexplainer':
            method_cfg['size_loss_mode'] = 'sum'
        for node, candidate in candidates.items():
            res = explainer.explain(model, data, node, int(prediction[node]), candidate,
                                    config=method_cfg, seed=0)
            if res.status != 'success' or res.edge_ids != candidate.edge_ids:
                raise RuntimeError(f'{dataset}/{method}/{node}: {res.status}: {res.error_message}')
            scores = validate_scores(res.scores, candidate.num_candidate_edges)
            for edge_id, (u, v), score in zip(res.edge_ids, candidate.candidate_pairs, scores):
                rows.append({'dataset': dataset, 'split': 'test', 'arch': 'gcn',
                             'gnn_seed': seed, 'method': method, 'explainer_seed': 0, 'seed': 0,
                             'run_id': f'{dataset}_gcn_g{seed}_{method}_e0_test',
                             'node_id': node, 'edge_id': edge_id, 'u': u, 'v': v,
                             'target_class': int(prediction[node]), 'importance_score': score,
                             'runtime_sec': res.runtime_sec, 'status': 'success',
                             'checkpoint_sha256': checkpoint_hash})
    score_path = output / dataset / 'edge_scores.csv'
    pd.DataFrame(rows).to_csv(score_path, index=False)

    # Read the interchange file back and require matching provenance and complete candidates.
    scores = pd.read_csv(score_path)
    if set(scores['checkpoint_sha256']) != {sha256(checkpoint)}:
        raise ValueError(f'{dataset}: smoke scores use a different checkpoint')
    metrics = []
    for (method, node), group in scores.groupby(['method', 'node_id']):
        candidate = candidates[node]
        group = group.sort_values('edge_id')
        pairs = list(group[['u', 'v']].itertuples(index=False, name=None))
        if pairs != candidate.candidate_pairs or set(group['target_class']) != {int(prediction[node])}:
            raise ValueError(f'{dataset}/{method}/{node}: candidates or predicted class mismatch')
        values = validate_scores(group['importance_score'], len(pairs))
        selected = rank_edges(values, 0)[:spec['main_budget']]
        fid = fidelity_selected(model, data, node, int(prediction[node]), pairs, selected)
        gt = ground_truth_metrics(pairs, values, data['edge_index'], data['gt_edge_mask'], selected)
        metrics.append({'method': method, 'node_id': node, 'gnn_seed': seed, **fid, **gt})
    expected_rows = len(candidates) * len(spec['methods'])
    if len(metrics) != expected_rows:
        raise ValueError(f'{dataset}: expected {expected_rows} smoke metric rows')
    metrics_path = output / dataset / 'metrics.csv'
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    write_json(output / dataset / 'manifest.json', {
        **execution_metadata(), 'mode': 'pn1_smoke', 'data_sha256': sha256(data_path),
        'node_list_sha256': sha256(chosen), 'checkpoint_sha256': checkpoint_hash,
        'source_scores_sha256': sha256(score_path), 'metrics_sha256': sha256(metrics_path),
        'metric_rows': len(metrics), 'error_count': 0,
    })
    print(f'SMOKE PASS {dataset}: {len(candidates)} nodes, {len(metrics)} metric rows', flush=True)


def run_script(name, *args):
    env = os.environ.copy()
    src_dir = str(PROJECT_ROOT / 'src')
    prev = env.get('PYTHONPATH', '')
    parts = [p for p in prev.split(os.pathsep) if p]
    if src_dir not in parts:
        env['PYTHONPATH'] = os.pathsep.join([src_dir, *parts]) if parts else src_dir
    threads = str(protocol().get('torch_threads', 2))
    env.setdefault('OMP_NUM_THREADS', threads)
    env.setdefault('MKL_NUM_THREADS', threads)
    subprocess.run([sys.executable, f'scripts/{name}.py', *map(str, args)],
                   cwd=PROJECT_ROOT, env=env, check=True)


def resolve_source_data(dataset, *, explicit_file=None, data_root=None):
    """Locate archived data.pt read-only without mutating the source directory."""
    if explicit_file is not None:
        return explicit_file
    candidates = []
    if data_root is not None:
        candidates.append(data_root / dataset / 'data.pt')
    candidates.extend([
        PROJECT_ROOT / 'results/data' / dataset / 'data.pt',
        PROJECT_ROOT / 'data' / dataset / 'data.pt',
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


FROZEN_OUTPUT_SUBDIRS = ('data', 'nodes', 'checkpoints', 'scores', 'eval', 'analysis', 'figures')


def _is_same_or_child(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_isolated_output_root(out_base: Path) -> Path:
    """Reject any output root that could overwrite frozen repo data, checkpoints, eval, or docs."""
    resolved = out_base.resolve()
    root_res = PROJECT_ROOT.resolve()
    frozen_exact = (root_res, (root_res / 'results').resolve())
    frozen_trees = tuple(
        (root_res / rel).resolve()
        for rel in (
            'data',
            'configs',
            'docs',
            'submission_midterm2',
            'results/data',
            'results/checkpoints',
            'results/scores',
            'results/eval',
            'results/analysis',
        )
    )
    if resolved in frozen_exact:
        raise ValueError(
            f'Refusing --out-root={resolved}: collides with frozen repository root/results. '
            f'Use an isolated directory such as results/repro_run or a path outside the repo.'
        )
    for tree in frozen_trees:
        if _is_same_or_child(resolved, tree):
            raise ValueError(
                f'Refusing --out-root={resolved}: overlaps frozen directory {tree}. '
                f'Use an isolated directory such as results/repro_run.'
            )
    for sub in FROZEN_OUTPUT_SUBDIRS:
        sub_path = (resolved / sub).resolve()
        for tree in frozen_trees:
            if _is_same_or_child(sub_path, tree) or _is_same_or_child(tree, sub_path):
                raise ValueError(
                    f'Refusing --out-root={resolved}: generated subdir {sub_path} overlaps frozen {tree}.'
                )
    return resolved


def run_full(data_root, spec, out_root=None):
    """Chuỗi đầy đủ cuối kỳ, đúng các lệnh đã dùng cho kết quả báo cáo (README, mục "Kết quả cuối kỳ").

    Ghi toàn bộ đầu ra (data copy, node lists, checkpoints, scores, eval, analysis, figures)
    vào thư mục riêng (mặc định ``results/repro_run``) để không ghi đè bất kỳ tệp đóng băng nào
    trong ``data/``, ``results/``, hay ``docs/figures/final/``. Chạy trên CPU với 2 luồng.
    """
    required = ['run_explainers', 'check_scores', 'evaluate', 'analyze_variance',
                'analyze_degree_mechanisms', 'error_analysis', 'summarize_main_results',
                'analyze_ensemble']
    missing = [f'scripts/{name}.py' for name in required
               if not (PROJECT_ROOT / f'scripts/{name}.py').is_file()]
    if missing:
        raise SystemExit('Missing entry points: ' + ', '.join(missing))
    out_base = assert_isolated_output_root(out_root or (PROJECT_ROOT / 'results/repro_run'))
    nodes_root = out_base / 'nodes'
    ckpt_root = out_base / 'checkpoints'
    scores_root = out_base / 'scores'
    eval_root = out_base / 'eval'
    analysis_root = out_base / 'analysis'
    figures_root = out_base / 'figures'
    seeds = {}
    for dataset in spec['dataset_order']:
        run_script('make_node_lists', '--datasets', dataset,
                   '--data-root', data_root, '--output', nodes_root)
        seeds[dataset] = train_dataset(dataset, data_root, ckpt_root, spec['gnn_seeds'])
    for dataset in spec['dataset_order']:
        primary_seed = spec['fixed_gnn_seed'] if spec['fixed_gnn_seed'] in seeds[dataset] else seeds[dataset][0]
        nodes_file = nodes_root / dataset / 'test_nodes.json'
        # Một lượt cho mỗi seed GNN để run_log.json của từng checkpoint chứa đủ ba phương pháp.
        for g in seeds[dataset]:
            run_script('run_explainers', '--dataset', dataset, '--split', 'test',
                       '--data-dir', data_root,
                       '--checkpoints-dir', ckpt_root,
                       '--nodes-file', nodes_file,
                       '--gnn-seeds', g, '--explainer-seeds', *spec['explainer_seeds'],
                       '--methods', *spec['methods'], '--protocol-saliency',
                       '--primary-gnn-seed', primary_seed,
                       '--gnn-size-loss-mode', 'sum', '--device', 'cpu',
                       '--out-dir', scores_root, '--resume')
        run_script('check_scores', scores_root / dataset,
                   '--checkpoints-dir', ckpt_root,
                   '--data-dir', data_root,
                   '--expected-nodes-file', nodes_file)
        out = eval_root / f'{dataset}_test'
        for g in seeds[dataset]:
            run_script('evaluate', '--dataset', dataset,
                       '--data', data_root / dataset / 'data.pt',
                       '--nodes', nodes_file,
                       '--checkpoints', ckpt_root / dataset,
                       '--scores-root', scores_root, '--out', out,
                       '--gnn-seeds', g, '--fixed-gnn-seed', primary_seed, '--parts-only')
        run_script('evaluate', '--dataset', dataset,
                   '--data', data_root / dataset / 'data.pt',
                   '--nodes', nodes_file,
                   '--checkpoints', ckpt_root / dataset,
                   '--scores-root', scores_root, '--out', out,
                   '--gnn-seeds', *seeds[dataset], '--fixed-gnn-seed', primary_seed, '--aggregate')
    bashapes_nodes = nodes_root / 'bashapes/test_nodes.json'
    run_script('analyze_degree_mechanisms',
               '--data', data_root / 'bashapes/data.pt',
               '--nodes', bashapes_nodes,
               '--checkpoints', ckpt_root / 'bashapes',
               '--out', analysis_root / 'a3_t2_t3')
    run_script('analyze_variance', '--eval-root', eval_root,
               '--out', analysis_root / 'a2', '--figures', figures_root)
    run_script('summarize_main_results', '--eval-root', eval_root, '--out', analysis_root / 'main')
    run_script('analyze_ensemble',
               '--scores-root', scores_root,
               '--eval-root', eval_root,
               '--a2-dir', analysis_root / 'a2',
               '--data-root', data_root,
               '--nodes-root', nodes_root,
               '--checkpoints-dir', ckpt_root,
               '--out', analysis_root / 'd1',
               '--doc', analysis_root / 'd1/D1_SUMMARY.md')
    run_script('error_analysis',
               '--data', data_root / 'bashapes/data.pt',
               '--nodes', bashapes_nodes,
               '--checkpoints', ckpt_root / 'bashapes',
               '--scores', scores_root / 'bashapes',
               '--t2-t3', analysis_root / 'a3_t2_t3/t2_t3_by_node.csv',
               '--out', analysis_root / 'a3_final')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--data-root', type=Path,
                        help='Read-only source directory containing {dataset}/data.pt')
    parser.add_argument('--out-root', type=Path,
                        help='Isolated output root for full reproduction (default: results/repro_run)')
    parser.add_argument('--bashapes-data', type=Path)
    parser.add_argument('--cora-data', type=Path)
    args = parser.parse_args(argv)
    spec = protocol()
    if args.smoke:
        smoke_root = PROJECT_ROOT / 'results/smoke'
        smoke_root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix='run-', dir=smoke_root))
        # Always stage into the isolated smoke directory; never write provenance.json into --data-root.
        staged_data_root = output / 'data'
        sources = {
            f'{ds}_data': resolve_source_data(
                ds, explicit_file=getattr(args, f'{ds}_data'), data_root=args.data_root
            )
            for ds in spec['dataset_order']
        }
        prepare(staged_data_root, **sources)
        for dataset in spec['dataset_order']:
            smoke_dataset(dataset, staged_data_root, output, spec)
        print(f'Smoke results: {output}')
    else:
        out_base = assert_isolated_output_root(args.out_root or (PROJECT_ROOT / 'results/repro_run'))
        staged_data_root = out_base / 'data'
        sources = {
            f'{ds}_data': resolve_source_data(
                ds, explicit_file=getattr(args, f'{ds}_data'), data_root=args.data_root
            )
            for ds in spec['dataset_order']
        }
        prepare(staged_data_root, **sources)
        run_full(staged_data_root, spec, out_root=out_base)


if __name__ == '__main__':
    main()
