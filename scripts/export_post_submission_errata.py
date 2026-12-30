"""Export post-submission errata tables directly from frozen Git CSVs (no 5x5 re-run).

Preserves all frozen 23/11 CSVs and manifests verbatim, and emits:
  1. results/analysis/main/post_submission_saliency_balanced.csv
     Equal-weight 5-GNN Saliency values vs unweighted (2/6 on g=1000) values for
     eval/summary.csv, Table 5.2 (Sal vs NF kappa@5), Table A.3 (|Sal - GNNE|, |Sal - PG|),
     and Q&A B2 (NF - Sal).
  2. results/analysis/main/post_submission_wilcoxon_holm_drop5.csv
     Paired two-sided Wilcoxon signed-rank + Holm correction across all 10 method pairs
     per dataset on 5-GNN-balanced Drop@5 (matching Section 3.8).
  3. results/analysis/main/post_submission_errata_manifest.json
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sna.core.provenance import execution_metadata, sha256, write_json
from sna.evaluation.stats import compare_many

DATASETS = ["bashapes", "cora"]
METHODS = ["saliency", "gnnexplainer", "pgexplainer", "nearest_first", "random"]


def sha256_lf_normalized(path: Path) -> str:
    """SHA-256 over text bytes with CRLF normalized to LF (matches Git blobs / Linux checkouts)."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _manifest_path_key(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def build_errata(eval_root: Path, out_dir: Path) -> None:
    eval_root = eval_root.resolve()
    out_dir = out_dir.resolve()
    sal_rows = []
    wilcoxon_rows = []
    inputs = {}
    inputs_raw = {}

    for ds in DATASETS:
        ds_dir = eval_root / f"{ds}_test"
        metrics_path = ds_dir / "metrics.csv"
        summary_path = ds_dir / "summary.csv"
        ag_sum_path = ds_dir / "agreement_summary.csv"
        ag_byg_path = ds_dir / "agreement_summary_by_g.csv"
        for p in (metrics_path, summary_path, ag_sum_path, ag_byg_path):
            key = _manifest_path_key(p)
            inputs[key] = sha256_lf_normalized(p)
            inputs_raw[key] = sha256(p)

        m = pd.read_csv(metrics_path)
        m5 = m[(m["budget"] == 5) & (m["status"] == "success")]
        unw = m5.groupby(["node_id", "method"])["fid_drop"].mean().unstack("method")
        bal = (
            m5.groupby(["node_id", "method", "g"])["fid_drop"]
            .mean()
            .groupby(level=[0, 1])
            .mean()
            .unstack("method")
        )

        # 1. Drop@5 Saliency & NF - Saliency
        sal_rows.append({
            "dataset": ds,
            "target": "eval_summary_and_qa_b2",
            "metric": "saliency_drop_at_5",
            "unweighted_frozen": float(unw["saliency"].mean()),
            "balanced_5gnn": float(bal["saliency"].mean()),
            "n_nodes": int(bal["saliency"].notna().sum()),
        })
        sal_rows.append({
            "dataset": ds,
            "target": "sec5_2_and_qa_b2",
            "metric": "nearest_first_minus_saliency_drop_at_5",
            "unweighted_frozen": float((unw["nearest_first"] - unw["saliency"]).mean()),
            "balanced_5gnn": float((bal["nearest_first"] - bal["saliency"]).mean()),
            "n_nodes": int(len(bal)),
        })

        # 2. Table 5.2: Sal vs NF kappa@5 (from agreement_summary vs agreement_summary_by_g)
        ags = pd.read_csv(ag_sum_path)
        ags_g = pd.read_csv(ag_byg_path)
        q = "(kind == 'ref_nearest_first') and (method_a == 'saliency') and (budget == 5) and (metric == 'kappa')"
        r_unw = ags.query(q).iloc[0]
        r_byg = ags_g.query(q)
        sal_rows.append({
            "dataset": ds,
            "target": "table_5_2",
            "metric": "kappa_at_5_saliency_vs_nearest_first",
            "unweighted_frozen": float(r_unw["mean"]),
            "balanced_5gnn": float(r_byg["mean"].mean()),
            "n_nodes": int(r_unw["n_valid_nodes"]),
        })

        # 3. Table A.3: mean |Drop@5(Sal) - Drop@5(other)|
        for other in ("gnnexplainer", "pgexplainer"):
            sal_rows.append({
                "dataset": ds,
                "target": "table_a3",
                "metric": f"mean_abs_diff_saliency_vs_{other}",
                "unweighted_frozen": float((unw["saliency"] - unw[other]).abs().mean()),
                "balanced_5gnn": float((bal["saliency"] - bal[other]).abs().mean()),
                "n_nodes": int(len(bal)),
            })

        # 4. Section 5.2 Wilcoxon + Holm across all 10 method pairs on balanced Drop@5
        pairs = {
            f"{a} vs {b}": (bal[a].to_numpy(float), bal[b].to_numpy(float))
            for a, b in itertools.combinations(METHODS, 2)
        }
        res = compare_many(pairs, seed=0)
        res.insert(0, "dataset", ds)
        res.insert(1, "budget", 5)
        res.insert(2, "metric", "fid_drop")
        wilcoxon_rows.append(res)

    out_dir.mkdir(parents=True, exist_ok=True)
    sal_df = pd.DataFrame(sal_rows)
    wil_df = pd.concat(wilcoxon_rows, ignore_index=True)

    sal_out = out_dir / "post_submission_saliency_balanced.csv"
    wil_out = out_dir / "post_submission_wilcoxon_holm_drop5.csv"
    sal_df.to_csv(sal_out, index=False, lineterminator="\n")
    wil_df.to_csv(wil_out, index=False, lineterminator="\n")

    write_json(
        out_dir / "post_submission_errata_manifest.json",
        {
            **execution_metadata(),
            "purpose": "Post-submission balanced Saliency & Section 5.2 Wilcoxon-Holm errata tables computed from frozen 23/11 CSVs without re-running the 5x5 grid.",
            "hash_policy": "inputs/outputs use LF-normalized SHA-256 (CRLF->LF) for cross-platform Windows/Linux Git parity; exact on-disk byte digests are also recorded in inputs_raw_sha256/outputs_raw_sha256. Output CSVs are emitted with explicit LF line endings.",
            "inputs": inputs,
            "inputs_raw_sha256": inputs_raw,
            "outputs": {
                sal_out.name: sha256_lf_normalized(sal_out),
                wil_out.name: sha256_lf_normalized(wil_out),
            },
            "outputs_raw_sha256": {
                sal_out.name: sha256(sal_out),
                wil_out.name: sha256(wil_out),
            },
        },
    )
    print(f"Wrote {sal_out} ({len(sal_df)} rows) and {wil_out} ({len(wil_df)} rows)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=ROOT / "results/eval")
    parser.add_argument("--out", type=Path, default=ROOT / "results/analysis/main")
    args = parser.parse_args(argv)
    build_errata(args.eval_root, args.out)


if __name__ == "__main__":
    main()
