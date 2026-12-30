"""Regression tests for post-submission audit fixes (30/12/2026)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_ensemble
import analyze_variance
import check_scores
import download_drive_assets
import error_analysis
import export_post_submission_errata
import prepare_datasets
import reproduce_all
import train_gnn
from analyze_variance import table_a2_3
from run_explainers import main as run_explainers_main, sha256_line_ending_variants
from sna.core.provenance import protocol, sha256
from sna.data.candidate_edges import extract_candidate_edges
from sna.evaluation import core
from sna.evaluation.runner import summary
from sna.evaluation.runner_v2 import ProvenanceError, main as evaluate_main, run as run_eval_v2
from sna.explainers.pgexplainer import PGExplainer, PGExplainerModel, resolve_pg_regularizers
from sna.models.gcn import GCN
from test_evaluator_v2 import World


def test_summary_balances_unequal_seed_counts_across_gnn_seeds():
    """Saliency runs e=0,1 on g=1000 and e=0 on g=1001..1004; each GNN must get equal 1/5 weight."""
    rows = [
        {"dataset": "bashapes", "g": 1000, "method": "saliency", "e": 0, "node_id": 1, "budget": 5, "fid_drop": 1.0},
        {"dataset": "bashapes", "g": 1000, "method": "saliency", "e": 1, "node_id": 1, "budget": 5, "fid_drop": 1.0},
        {"dataset": "bashapes", "g": 1001, "method": "saliency", "e": 0, "node_id": 1, "budget": 5, "fid_drop": 0.0},
        {"dataset": "bashapes", "g": 1002, "method": "saliency", "e": 0, "node_id": 1, "budget": 5, "fid_drop": 0.0},
        {"dataset": "bashapes", "g": 1003, "method": "saliency", "e": 0, "node_id": 1, "budget": 5, "fid_drop": 0.0},
        {"dataset": "bashapes", "g": 1004, "method": "saliency", "e": 0, "node_id": 1, "budget": 5, "fid_drop": 0.0},
    ]
    balanced = summary(rows, ["dataset", "method", "budget"], ["fid_drop"], balance_cols=["g"])
    assert balanced.loc[0, "mean"] == pytest.approx(0.2, abs=1e-12)


def test_table_a2_3_balances_saliency_across_gnn_seeds():
    """table_a2_3 must weight every GNN seed equally before taking |Sal - other|."""
    rows = []
    for g, sal_val in [(1000, 1.0), (1001, 0.0), (1002, 0.0), (1003, 0.0), (1004, 0.0)]:
        sal_seeds = (0, 1) if g == 1000 else (0,)
        for e in sal_seeds:
            rows.append(dict(kind="explainer", budget=5, status="success", g=g, node_id=7, method="saliency", e=e, fid_drop=sal_val))
        for meth, val in [("gnnexplainer", 0.0), ("pgexplainer", 0.5)]:
            for e in (0, 1):
                rows.append(dict(kind="explainer", budget=5, status="success", g=g, node_id=7, method=meth, e=e, fid_drop=val))
    df = pd.DataFrame(rows)
    out = table_a2_3("bashapes", df, budget=5).set_index("item")["value"]
    assert out["mean_abs_method_diff_saliency_vs_gnnexplainer"] == pytest.approx(0.2, abs=1e-12)
    assert out["mean_abs_method_diff_saliency_vs_pgexplainer"] == pytest.approx(0.3, abs=1e-12)


def test_aggregate_raises_provenance_error_when_csv_disappears_after_parts(tmp_path):
    """Deleting/renaming a score CSV after --parts-only must raise ProvenanceError, never silently drop cross_gnn rows."""
    world = World(tmp_path, gnn_seeds=(1000, 1001), same_checkpoint=True)
    last_file = None
    for g in (1000, 1001):
        for e in (0, 1):
            last_file = world.write(g, "gnnexplainer", e)
    cfg = world.cfg(gnn_seeds=(1000, 1001))
    run_eval_v2(cfg, "parts")
    assert last_file is not None
    last_file.rename(last_file.with_suffix(".bak"))
    with pytest.raises(ProvenanceError, match="missing_csv|thiếu="):
        run_eval_v2(cfg, "aggregate")


def test_fidelity_selected_canonicalizes_reversed_edge_pair(tmp_path):
    """fidelity_selected must treat (u, v) and (v, u) identically instead of dropping u > v."""
    world = World(tmp_path, gnn_seeds=(1000,))
    torch.manual_seed(19)
    model = GCN(3, 6, 3).eval()
    f_fwd = core.fidelity_selected(model, world.data, 1, 1, [(0, 1)], [0])
    f_rev = core.fidelity_selected(model, world.data, 1, 1, [(1, 0)], [0])
    assert f_rev["fid_drop"] == pytest.approx(f_fwd["fid_drop"], abs=1e-12)
    assert f_rev["fid_inv"] == pytest.approx(f_fwd["fid_inv"], abs=1e-12)


def test_pgexplainer_does_not_pollute_gnn_grads_and_returns_empty_candidates(tmp_path):
    """PGExplainer must not leave .grad on base GNN params and must emit status='empty_candidates' on isolated nodes."""
    world = World(tmp_path, gnn_seeds=(1000,))
    torch.manual_seed(7)
    model = GCN(3, 6, 3).eval()
    assert all(p.requires_grad for p in model.parameters())
    pg_model = PGExplainerModel(model=model, device=torch.device("cpu"), seed=0)
    pg_model.train_on_graph(world.data, epochs=1, seed=0)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())

    cand = extract_candidate_edges(world.data["edge_index"], 13, num_nodes=14)
    assert cand.num_candidate_edges == 0
    res = PGExplainer(trained_model=pg_model).explain(model, world.data, 13, 0, cand, config={}, seed=0)
    assert res.status == "empty_candidates"
    assert res.scores == []


def test_resolve_pg_regularizers_and_sha256_chunked(tmp_path):
    """Verify documented PGExplainer size/entropy regularizers and Python 3.10-safe sha256."""
    assert resolve_pg_regularizers(700) == (0.005, 0.05)
    assert resolve_pg_regularizers(2708) == (0.0001, 0.005)
    assert resolve_pg_regularizers(2708, coeff_size=0.01, coeff_ent=0.02) == (0.01, 0.02)

    sample = tmp_path / "sample.txt"
    sample.write_bytes(b"line1\nline2\n")
    d1 = sha256(sample)
    assert len(d1) == 64
    variants = sha256_line_ending_variants(sample)
    assert d1 in variants and len(variants) == 2


def test_run_explainers_resume_accepts_lf_crlf_node_list_hash(tmp_path):
    """--resume must succeed when run_log.json recorded CRLF node_list_sha256 but checkout has LF bytes."""
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "scores"
    (data_dir / "bashapes").mkdir(parents=True)
    (ckpt_dir / "bashapes").mkdir(parents=True)

    torch.manual_seed(0)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long)
    x = torch.randn(5, 4)
    y = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
    train_mask = torch.tensor([True, True, True, False, False])
    val_mask = torch.tensor([False, False, False, True, False])
    test_mask = torch.tensor([False, False, False, False, True])
    torch.save(
        {"x": x, "edge_index": edge_index, "y": y, "train_mask": train_mask, "val_mask": val_mask, "test_mask": test_mask},
        data_dir / "bashapes/data.pt",
    )
    model = GCN(4, 8, 2, dropout=0.0).eval()
    with torch.no_grad():
        pred = model(x, edge_index).argmax(dim=-1)
    torch.save(
        {"state_dict": model.state_dict(), "pred": pred, "in_dim": 4, "hidden": 8, "n_classes": 2, "dropout": 0.0},
        ckpt_dir / "bashapes/gcn_s1000.pt",
    )

    nodes_file = tmp_path / "test_nodes.json"
    nodes_text = json.dumps({"nodes": [0, 1]}, indent=2) + "\n"
    # First run with CRLF file
    nodes_file.write_bytes(nodes_text.replace("\n", "\r\n").encode("utf-8"))
    rc1 = run_explainers_main([
        "--dataset", "bashapes", "--split", "test",
        "--data-dir", str(data_dir), "--checkpoints-dir", str(ckpt_dir),
        "--nodes-file", str(nodes_file), "--out-dir", str(out_dir),
        "--gnn-seeds", "1000", "--explainer-seeds", "0",
        "--methods", "saliency", "--device", "cpu",
    ])
    assert rc1 == 0
    # Switch nodes_file to LF (simulating .gitattributes LF checkout on clean clone) and --resume
    nodes_file.write_bytes(nodes_text.encode("utf-8"))
    rc2 = run_explainers_main([
        "--dataset", "bashapes", "--split", "test",
        "--data-dir", str(data_dir), "--checkpoints-dir", str(ckpt_dir),
        "--nodes-file", str(nodes_file), "--out-dir", str(out_dir),
        "--gnn-seeds", "1000", "--explainer-seeds", "0",
        "--methods", "saliency", "--device", "cpu", "--resume",
    ])
    assert rc2 == 0
    log = json.loads((out_dir / "bashapes/gcn_s1000/run_log.json").read_text(encoding="utf-8"))
    assert log["torch_threads"] >= 1
    assert "platform" in log


def test_single_gnn_aggregate_raises_provenance_error_when_csv_disappears_or_mutates(tmp_path):
    """Single-GNN aggregate must also re-verify source CSV presence and SHA-256 against part_manifest.json."""
    world = World(tmp_path, gnn_seeds=(1000,))
    f0 = world.write(1000, "gnnexplainer", 0)
    f1 = world.write(1000, "gnnexplainer", 1)
    cfg = world.cfg(gnn_seeds=(1000,))
    run_eval_v2(cfg, "parts")

    # 1. Disappearing CSV after parts -> ProvenanceError
    bak = f1.with_suffix(".bak")
    f1.rename(bak)
    with pytest.raises(ProvenanceError, match="missing_csv|thiếu="):
        run_eval_v2(cfg, "aggregate")
    bak.rename(f1)

    # 2. Mutated CSV content after parts -> ProvenanceError (sha256 mismatch)
    f0.write_text(f0.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="sha256"):
        run_eval_v2(cfg, "aggregate")


def test_pgexplainer_resume_preserves_thread_provenance_and_blocks_thread_mix(tmp_path):
    """PGExplainer --resume must block mixing torch_threads, keep log untouched on full skip, and clarify legacy logs."""
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "scores"
    (data_dir / "bashapes").mkdir(parents=True)
    (ckpt_dir / "bashapes").mkdir(parents=True)

    torch.manual_seed(11)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4, 4, 0], [1, 0, 2, 1, 3, 2, 4, 3, 0, 4]], dtype=torch.long
    )
    x = torch.randn(5, 4)
    y = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
    train_mask = torch.tensor([True, True, True, False, False])
    val_mask = torch.tensor([False, False, False, True, False])
    test_mask = torch.tensor([False, False, False, False, True])
    torch.save(
        {"x": x, "edge_index": edge_index, "y": y, "train_mask": train_mask, "val_mask": val_mask, "test_mask": test_mask},
        data_dir / "bashapes/data.pt",
    )
    model = GCN(4, 8, 2, dropout=0.0).eval()
    with torch.no_grad():
        pred = model(x, edge_index).argmax(dim=-1)
    torch.save(
        {"state_dict": model.state_dict(), "pred": pred, "in_dim": 4, "hidden": 8, "n_classes": 2, "dropout": 0.0},
        ckpt_dir / "bashapes/gcn_s1000.pt",
    )
    nodes_file = tmp_path / "test_nodes.json"
    nodes_file.write_text(json.dumps({"nodes": [4]}), encoding="utf-8")

    base_args = [
        "--dataset", "bashapes", "--split", "test",
        "--data-dir", str(data_dir), "--checkpoints-dir", str(ckpt_dir),
        "--nodes-file", str(nodes_file), "--out-dir", str(out_dir),
        "--gnn-seeds", "1000", "--methods", "pgexplainer",
        "--pg-epochs", "1", "--device", "cpu",
    ]
    assert run_explainers_main(base_args + ["--explainer-seeds", "0", "--torch-threads", "1"]) == 0

    log_path = out_dir / "bashapes/gcn_s1000/run_log.json"
    orig_bytes = log_path.read_bytes()
    orig_log = json.loads(orig_bytes.decode("utf-8"))
    rid = "bashapes_gcn_g1000_pgexplainer_e0_test"
    assert orig_log["torch_threads"] == 1
    assert orig_log["runs_by_id"][rid]["torch_threads"] == 1

    # 1. Resuming with a different --torch-threads (even on full skip!) MUST raise and keep run_log.json intact
    with pytest.raises(ValueError, match="torch_threads"):
        run_explainers_main(base_args + ["--explainer-seeds", "0", "--torch-threads", "2", "--resume"])
    assert log_path.read_bytes() == orig_bytes

    # 2. Partial resume with different --torch-threads MUST also refuse mixing
    with pytest.raises(ValueError, match="torch_threads"):
        run_explainers_main(base_args + ["--explainer-seeds", "0", "1", "--torch-threads", "2", "--resume"])
    assert log_path.read_bytes() == orig_bytes

    # 3. Full skip with matching --torch-threads MUST leave run_log.json byte-for-byte unchanged
    assert run_explainers_main(base_args + ["--explainer-seeds", "0", "--torch-threads", "1", "--resume"]) == 0
    assert log_path.read_bytes() == orig_bytes

    # 4. Legacy run_log.json without coeff_size/coeff_ent gives actionable guidance for fresh --out-dir
    legacy_log = json.loads(orig_bytes.decode("utf-8"))
    for target in (legacy_log["hyperparams"]["pgexplainer"], legacy_log["runs_by_id"][rid]["hyperparams"]):
        target.pop("coeff_size", None)
        target.pop("coeff_ent", None)
    log_path.write_text(json.dumps(legacy_log, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy run_log.json.*fresh --out-dir"):
        run_explainers_main(base_args + ["--explainer-seeds", "0", "--torch-threads", "1", "--resume"])


def test_export_errata_accepts_relative_and_external_eval_root(tmp_path):
    """export_post_submission_errata.py must accept relative --eval-root and paths outside the repo."""
    # Relative path inside repo
    rel_out = tmp_path / "rel_out"
    export_post_submission_errata.main(["--eval-root", "results/eval", "--out", str(rel_out)])
    rel_manifest = json.loads((rel_out / "post_submission_errata_manifest.json").read_text(encoding="utf-8"))
    assert "results/eval/bashapes_test/metrics.csv" in rel_manifest["inputs"]

    # External path outside repo
    ext_eval = tmp_path / "ext_eval"
    for ds in ("bashapes", "cora"):
        dst = ext_eval / f"{ds}_test"
        dst.mkdir(parents=True)
        for name in ("metrics.csv", "summary.csv", "agreement_summary.csv", "agreement_summary_by_g.csv"):
            shutil.copyfile(ROOT / "results/eval" / f"{ds}_test" / name, dst / name)
    ext_out = tmp_path / "ext_out"
    export_post_submission_errata.main(["--eval-root", str(ext_eval), "--out", str(ext_out)])
    ext_manifest = json.loads((ext_out / "post_submission_errata_manifest.json").read_text(encoding="utf-8"))
    assert len(ext_manifest["inputs"]) == 8
    assert (ext_out / "post_submission_saliency_balanced.csv").is_file()


def test_download_drive_assets_rejects_empty_or_comment_only_sha256sums(tmp_path):
    """An empty or comment-only SHA256SUMS.txt must fail instead of returning exit 0."""
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text("# comment only\n   \n# another comment\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No checksum entries"):
        download_drive_assets.parse_sha256sums(sums)
    with pytest.raises(ValueError, match="No checksum entries"):
        download_drive_assets.verify(tmp_path, {})
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/download_drive_assets.py"),
         "--root", str(tmp_path), "--sha256sums", str(sums)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode != 0


def test_reproduce_all_run_full_wires_isolated_paths_for_every_stage(tmp_path, monkeypatch):
    """reproduce_all.run_full must route every stage (data, nodes, checkpoints, A2, figures, D1) under out_root."""
    out_root = (tmp_path / "repro_iso").resolve()
    data_root = out_root / "data"
    calls = []

    def fake_train_dataset(dataset, d_root, ckpt_root, gnn_seeds):
        assert Path(d_root) == data_root
        assert Path(ckpt_root) == out_root / "checkpoints"
        return [1005, 1001] if dataset == "bashapes" else [1000, 1001]

    def fake_run_script(name, *args):
        calls.append((name, [str(a) for a in args]))

    monkeypatch.setattr(reproduce_all, "train_dataset", fake_train_dataset)
    monkeypatch.setattr(reproduce_all, "run_script", fake_run_script)

    spec = {
        **protocol(),
        "gnn_seeds": [1000, 1001],
        "explainer_seeds": [0, 1],
    }
    reproduce_all.run_full(data_root, spec, out_root=out_root)

    by_name = {}
    for name, argv in calls:
        by_name.setdefault(name, []).append(argv)

    # make_node_lists writes under out_root/nodes
    for argv in by_name["make_node_lists"]:
        assert "--output" in argv
        assert Path(argv[argv.index("--output") + 1]) == out_root / "nodes"

    # check_scores receives --checkpoints-dir, --data-dir, and --expected-nodes-file under out_root
    for argv in by_name["check_scores"]:
        assert Path(argv[argv.index("--checkpoints-dir") + 1]) == out_root / "checkpoints"
        assert Path(argv[argv.index("--data-dir") + 1]) == data_root
        assert Path(argv[argv.index("--expected-nodes-file") + 1]).is_relative_to(out_root / "nodes")

    # evaluate receives isolated --nodes, --checkpoints, and --fixed-gnn-seed (including replaced 1005)
    eval_bs = [argv for argv in by_name["evaluate"] if argv[argv.index("--dataset") + 1] == "bashapes"]
    assert all(argv[argv.index("--fixed-gnn-seed") + 1] == "1005" for argv in eval_bs)
    assert all(Path(argv[argv.index("--nodes") + 1]).is_relative_to(out_root / "nodes") for argv in eval_bs)

    # analyze_variance writes figures under out_root/figures, NOT docs/figures/final
    av_argv = by_name["analyze_variance"][0]
    assert Path(av_argv[av_argv.index("--figures") + 1]) == out_root / "figures"

    # analyze_ensemble receives --a2-dir, --data-root, --nodes-root, --checkpoints-dir under out_root
    ae_argv = by_name["analyze_ensemble"][0]
    assert Path(ae_argv[ae_argv.index("--a2-dir") + 1]) == out_root / "analysis/a2"
    assert Path(ae_argv[ae_argv.index("--data-root") + 1]) == data_root
    assert Path(ae_argv[ae_argv.index("--nodes-root") + 1]) == out_root / "nodes"
    assert Path(ae_argv[ae_argv.index("--checkpoints-dir") + 1]) == out_root / "checkpoints"


@pytest.mark.skipif(
    not (ROOT / "results/data/bashapes/data.pt").is_file()
    or not (ROOT / "results/checkpoints/bashapes/gcn_s1000.pt").is_file(),
    reason="archived bashapes data/checkpoint not present",
)
def test_isolated_two_hash_checkpoints_check_scores_and_d1_without_touching_frozen_files(tmp_path):
    """Mini integration test with two different-hash checkpoint dirs verifying check_scores, D1, and zero frozen writes."""
    frozen_files = [
        ROOT / "results/data/bashapes/provenance.json",
        ROOT / "results/data/cora/provenance.json",
        ROOT / "data/bashapes/test_nodes.json",
        ROOT / "data/cora/test_nodes.json",
        ROOT / "docs/figures/final/a2_bashapes.png",
        ROOT / "docs/figures/final/a2_cora.png",
    ]
    frozen_before = {p: sha256(p) for p in frozen_files if p.is_file()}

    out_root = tmp_path / "iso_run"
    data_root = out_root / "data"
    nodes_root = out_root / "nodes"
    ckpt_root = out_root / "checkpoints"
    scores_root = out_root / "scores"
    eval_root = out_root / "eval"
    a2_out = out_root / "analysis/a2"
    d1_out = out_root / "analysis/d1"
    fig_out = out_root / "figures"

    # Stage archived data read-only into out_root/data
    prepare_datasets.stage_dataset(
        "bashapes",
        data_root / "bashapes/data.pt",
        ROOT / "results/data/bashapes/data.pt",
        protocol()["datasets"]["bashapes"],
    )
    data_sha = sha256(data_root / "bashapes/data.pt")
    full_nodes = json.loads((ROOT / "data/bashapes/test_nodes.json").read_text(encoding="utf-8"))["nodes"]
    mini_nodes = full_nodes[:3]
    nodes_file = nodes_root / "bashapes/test_nodes.json"
    nodes_file.parent.mkdir(parents=True, exist_ok=True)
    nodes_file.write_text(
        json.dumps({"dataset": "bashapes", "split": "test", "data_sha256": data_sha, "nodes": mini_nodes}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Train a fast 2-epoch checkpoint -> guaranteed different SHA-256 from frozen results/checkpoints
    train_gnn.train_dataset("bashapes", data_root, ckpt_root, [1000], epochs=2)
    new_ckpt = ckpt_root / "bashapes/gcn_s1000.pt"
    frozen_ckpt = ROOT / "results/checkpoints/bashapes/gcn_s1000.pt"
    assert sha256(new_ckpt) != sha256(frozen_ckpt)

    # Run all 3 explainers (5 explainer seeds so D1 2v3 splits work)
    assert run_explainers_main([
        "--dataset", "bashapes", "--split", "test",
        "--data-dir", str(data_root),
        "--checkpoints-dir", str(ckpt_root),
        "--nodes-file", str(nodes_file),
        "--gnn-seeds", "1000", "--explainer-seeds", "0", "1", "2", "3", "4",
        "--methods", "saliency", "gnnexplainer", "pgexplainer",
        "--protocol-saliency", "--primary-gnn-seed", "1000",
        "--gnn-epochs", "2", "--gnn-size-loss-mode", "sum",
        "--pg-epochs", "1", "--torch-threads", "2",
        "--device", "cpu", "--out-dir", str(scores_root),
    ]) == 0

    # check_scores against FROZEN checkpoints must FAIL with checkpoint_hash_mismatch
    rep_wrong = check_scores.validate_scores_dir(
        scores_path=scores_root / "bashapes",
        checkpoints_dir=ROOT / "results/checkpoints",
        data_dir=data_root,
        expected_nodes_file=nodes_file,
    )
    assert rep_wrong["status"] == "FAIL"
    assert any(e["check"] == "checkpoint_hash_mismatch" for e in rep_wrong["errors"])

    # check_scores against NEW checkpoints must PASS
    rep_right = check_scores.validate_scores_dir(
        scores_path=scores_root / "bashapes",
        checkpoints_dir=ckpt_root,
        data_dir=data_root,
        expected_nodes_file=nodes_file,
    )
    assert rep_right["status"] == "PASS", rep_right["errors"]

    # Evaluate (parts + aggregate) + A2 variance into isolated dirs
    eval_bs = eval_root / "bashapes_test"
    for mode_flag in ("--parts-only", "--aggregate"):
        assert evaluate_main([
            "--dataset", "bashapes",
            "--data", str(data_root / "bashapes/data.pt"),
            "--nodes", str(nodes_file),
            "--checkpoints", str(ckpt_root / "bashapes"),
            "--scores-root", str(scores_root),
            "--out", str(eval_bs),
            "--gnn-seeds", "1000", "--fixed-gnn-seed", "1000",
            mode_flag,
        ]) == 0
    assert analyze_variance.main([
        "--eval-root", str(eval_root),
        "--out", str(a2_out),
        "--figures", str(fig_out),
        "--datasets", "bashapes",
    ]) == 0
    assert (fig_out / "a2_bashapes.png").is_file()

    # D1 against FROZEN checkpoints (default) must FAIL with ProvenanceError (hash check preserved!)
    with pytest.raises(ProvenanceError, match="Hash checkpoint LỆCH"):
        analyze_ensemble.main([
            "--scores-root", str(scores_root),
            "--eval-root", str(eval_root),
            "--a2-dir", str(a2_out),
            "--data-root", str(data_root),
            "--nodes-root", str(nodes_root),
            "--datasets", "bashapes", "--gnn-seeds", "1000",
            "--workers", "1",
            "--out", str(d1_out), "--doc", str(d1_out / "D1_SUMMARY.md"),
        ])

    # D1 against NEW checkpoints must PASS and record the new checkpoint hash
    assert analyze_ensemble.main([
        "--scores-root", str(scores_root),
        "--eval-root", str(eval_root),
        "--a2-dir", str(a2_out),
        "--data-root", str(data_root),
        "--nodes-root", str(nodes_root),
        "--checkpoints-dir", str(ckpt_root),
        "--datasets", "bashapes",
        "--workers", "1",
        "--out", str(d1_out), "--doc", str(d1_out / "D1_SUMMARY.md"),
    ]) == 0
    d1_manifest = json.loads((d1_out / "manifest.json").read_text(encoding="utf-8"))
    assert d1_manifest["inputs_sha256"]["bashapes/g1000"]["checkpoint_sha256"] == sha256(new_ckpt)

    # Every frozen file must retain its exact pre-run SHA-256
    for p, before_hash in frozen_before.items():
        assert sha256(p) == before_hash, f"Frozen file mutated: {p}"


def test_reproduce_all_blocks_frozen_out_root_and_smoke_data_root_preserves_provenance(tmp_path, monkeypatch):
    """--out-root colliding with frozen dirs must raise before writing; --smoke --data-root results/data must keep provenance.json untouched."""
    prov_files = [
        ROOT / "results/data/bashapes/provenance.json",
        ROOT / "results/data/cora/provenance.json",
    ]
    before = {p: sha256(p) for p in prov_files if p.is_file()}

    for bad_out in ("results", ".", "results/data", "results/checkpoints", "data", "docs"):
        with pytest.raises(ValueError, match="Refusing --out-root"):
            reproduce_all.main(["--out-root", bad_out])

    seen_roots = []

    def fake_smoke_dataset(dataset, data_root, output, spec):
        seen_roots.append((dataset, Path(data_root).resolve(), Path(output).resolve()))
        assert Path(data_root).resolve() != (ROOT / "results/data").resolve()
        assert Path(data_root).resolve() == (Path(output) / "data").resolve()

    monkeypatch.setattr(reproduce_all, "smoke_dataset", fake_smoke_dataset)
    try:
        reproduce_all.main(["--smoke", "--data-root", "results/data"])
    finally:
        for _, _, out_dir in seen_roots:
            shutil.rmtree(out_dir, ignore_errors=True)
        smoke_parent = ROOT / "results/smoke"
        if smoke_parent.is_dir() and not any(smoke_parent.iterdir()):
            smoke_parent.rmdir()

    assert len(seen_roots) == 2
    for p, h in before.items():
        assert sha256(p) == h, f"Frozen provenance changed: {p}"


@pytest.mark.skipif(
    not (ROOT / "results/data/bashapes/data.pt").is_file(),
    reason="archived bashapes data.pt not present",
)
def test_error_analysis_compute_checks_saliency_determinism_for_default_and_replaced_seed(tmp_path):
    """FB-3 compute() must detect Saliency e=0 vs e=1 drift for both default g=1000 and replaced g=1005."""
    data_path = ROOT / "results/data/bashapes/data.pt"
    data = torch.load(data_path, weights_only=True, map_location="cpu")
    mini_nodes = json.loads((ROOT / "data/bashapes/test_nodes.json").read_text(encoding="utf-8"))["nodes"][:3]
    cfg = {**protocol(), "explainer_seeds": [0], "tie_sensitivity_seeds": [0]}

    for fixed_g in (1000, 1005):
        ckpt_dir = tmp_path / f"ckpt_{fixed_g}"
        info = train_gnn.train_one("bashapes", data_path, ckpt_dir, fixed_g, epochs=2)
        (ckpt_dir / "selection.json").write_text(
            json.dumps({"selected_seeds": [fixed_g], "fixed_seed": fixed_g}), encoding="utf-8"
        )
        ckpt_path = ckpt_dir / f"gcn_s{fixed_g}.pt"
        _, pred, _ = train_gnn.load_run_model(ckpt_path, data, data_path)
        digest = info["checkpoint_sha256"]

        def make_rows(perturb_e1: bool):
            rows = []
            for nid in mini_nodes:
                cand = extract_candidate_edges(data["edge_index"], nid, num_nodes=len(data["x"]))
                for method, e_list in (("saliency", [0, 1]), ("gnnexplainer", [0]), ("pgexplainer", [0])):
                    for e in e_list:
                        for idx, (eid, (u, v)) in enumerate(zip(cand.edge_ids, cand.candidate_pairs)):
                            sc = float(idx + 1) / (len(cand.edge_ids) + 1)
                            if perturb_e1 and method == "saliency" and e == 1 and idx == 0:
                                sc += 0.25
                            rows.append(dict(
                                gnn_seed=fixed_g, node_id=nid, method=method, explainer_seed=e,
                                edge_id=eid, u=u, v=v, target_class=int(pred[nid]),
                                importance_score=sc, checkpoint_sha256=digest,
                            ))
            return pd.DataFrame(rows)

        args = type("Args", (), {"midterm": None, "checkpoints": ckpt_dir, "saliency_scores": None})()
        # 1. Matching e=0 and e=1 passes
        loaded_ok = (data, data_path, mini_nodes, [fixed_g], [0], {fixed_g: ckpt_path},
                     make_rows(False), [], ("saliency", "gnnexplainer", "pgexplainer", "nearest_first"))
        rows_df, *_ = error_analysis.compute(args, cfg, loaded_ok)
        assert not rows_df.empty

        # 2. Perturbed e=1 MUST fail loudly for BOTH g=1000 and replaced g=1005
        loaded_bad = (data, data_path, mini_nodes, [fixed_g], [0], {fixed_g: ckpt_path},
                      make_rows(True), [], ("saliency", "gnnexplainer", "pgexplainer", "nearest_first"))
        with pytest.raises(ValueError, match="Saliency differs across seeds"):
            error_analysis.compute(args, cfg, loaded_bad)

    # Also verify A2 table_a2_1 & D1 stability lookup handle replaced fixed seed g=1005 cleanly
    comp = {
        "within_g": {m: pd.Series([0.5, 0.6], index=[1, 2]) for m in analyze_variance.METHODS},
        "within_all": {m: pd.Series([0.5, 0.6], index=[1, 2]) for m in analyze_variance.METHODS},
        "cross": {m: pd.Series([0.4, 0.5], index=[1, 2]) for m in analyze_variance.METHODS},
        "cross_diff": {m: pd.Series([0.3, 0.4], index=[1, 2]) for m in analyze_variance.METHODS},
        "ref_nf": {m: pd.Series([0.2, 0.3], index=[1, 2]) for m in analyze_variance.METHODS},
    }
    a2_1 = analyze_variance.table_a2_1("bashapes", comp, pd.DataFrame(), 5, "kappa", fixed_gnn=1005)
    assert "I_within_g1005" in a2_1.columns
    assert (a2_1["fixed_gnn_seed"] == 1005).all()


def test_export_errata_emits_lf_csvs_and_lf_normalized_hashes_match_crlf_and_lf_inputs(tmp_path):
    """Output errata CSVs must use LF line endings and manifest LF-normalized hashes must match across LF/CRLF checkouts."""
    eval_lf = tmp_path / "eval_lf"
    eval_crlf = tmp_path / "eval_crlf"
    for ds in ("bashapes", "cora"):
        (eval_lf / f"{ds}_test").mkdir(parents=True)
        (eval_crlf / f"{ds}_test").mkdir(parents=True)
        for name in ("metrics.csv", "summary.csv", "agreement_summary.csv", "agreement_summary_by_g.csv"):
            raw = (ROOT / "results/eval" / f"{ds}_test" / name).read_bytes()
            lf_bytes = raw.replace(b"\r\n", b"\n")
            crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
            (eval_lf / f"{ds}_test" / name).write_bytes(lf_bytes)
            (eval_crlf / f"{ds}_test" / name).write_bytes(crlf_bytes)

    out_lf = tmp_path / "out_lf"
    out_crlf = tmp_path / "out_crlf"
    export_post_submission_errata.build_errata(eval_lf, out_lf)
    export_post_submission_errata.build_errata(eval_crlf, out_crlf)

    m_lf = json.loads((out_lf / "post_submission_errata_manifest.json").read_text(encoding="utf-8"))
    m_crlf = json.loads((out_crlf / "post_submission_errata_manifest.json").read_text(encoding="utf-8"))

    # LF-normalized input hashes match across LF and CRLF trees (only raw digests differ)
    assert list(m_lf["inputs"].values()) == list(m_crlf["inputs"].values())
    assert list(m_lf["inputs_raw_sha256"].values()) != list(m_crlf["inputs_raw_sha256"].values())

    # Output CSVs are pure LF, byte-identical across runs, and raw hash == LF-normalized hash
    for fname in ("post_submission_saliency_balanced.csv", "post_submission_wilcoxon_holm_drop5.csv"):
        b_lf = (out_lf / fname).read_bytes()
        b_crlf = (out_crlf / fname).read_bytes()
        assert b"\r\n" not in b_lf
        assert b_lf == b_crlf
        assert m_lf["outputs"][fname] == m_crlf["outputs"][fname] == m_lf["outputs_raw_sha256"][fname]
