import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import degree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from analyze_t2_controls import deletion_probabilities, matched_deletions
from sna.models.gcn import GCN


def test_controls_use_distinct_background_pairs_and_preserve_direct_count():
    candidates = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 3), (2, 4)]
    motif_pairs = {(0, 1), (1, 2)}
    motif, controls, audit = matched_deletions(candidates, motif_pairs, 0, repeats=8, seed=5)
    assert set(motif) == motif_pairs
    assert audit['motif_direct'] == 1
    for design, draws in controls.items():
        assert all(len(set(draw)) == len(motif) and motif_pairs.isdisjoint(draw) for draw in draws)
        if design == 'edge_count_and_direct':
            assert all(sum(0 in edge for edge in draw) == 1 for draw in draws)
    assert controls == matched_deletions(candidates, motif_pairs, 0, repeats=8, seed=5)[1]

    _, controls, audit = matched_deletions(
        [(0, 1), (1, 2), (2, 3), (2, 4)], motif_pairs, 0, repeats=2, seed=0)
    assert set(controls) == {'edge_count'}
    assert audit['edge_count_and_direct_exclusion'] == 'insufficient_background_edges'


def test_batched_predictions_match_independent_full_graph_forwards():
    edges = torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]])
    original_degree = degree(edges[0], 3)
    x = torch.stack((original_degree, original_degree.sqrt(), torch.arange(3)), dim=1)
    pair_codes = edges.min(0).values * len(x) + edges.max(0).values
    model = GCN(3, 4, 2).eval()
    deletions = [[(0, 1)], [(0, 1), (0, 2)], [(1, 2)]]
    independent = []
    with torch.inference_mode():
        for pairs in deletions:
            retained = edges[:, ~torch.isin(pair_codes, torch.tensor([u * len(x) + v for u, v in pairs]))]
            updated = x.clone()
            updated[:, 0] = degree(retained[0], len(x))
            updated[:, 1] = updated[:, 0].sqrt()
            independent.append([model(features, retained)[0].softmax(-1)[1].item()
                                for features in (x, updated)])
        batched = deletion_probabilities(model, x, edges, pair_codes, deletions, 0, 1, batch_size=2)
    np.testing.assert_allclose(batched, independent, atol=1e-7, rtol=0)
