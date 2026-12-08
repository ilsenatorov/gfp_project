"""Add feasible singles/pairs to the frozen raw-brightness RQ1 matrices.

Original protocols and fits remain immutable. The extension has its own protocol,
and publication combines metrics only after checking both sets of fit provenance.
"""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import shutil

from scripts import peak_matrix_raw as original
from scripts.peak_rotation.common import ROOT, digest, read_csv, write_csv

parent = original.parent
engine = parent.engine
RAW = Path("/data/users/akolchina/gfp_project/peak_matrix_raw_extension_seed42_46")
PUB = original.PUB


def hashes():
    return {**original.hashes(), str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}


def configure(d):
    original.configure(d)
    engine.hashes = hashes


def prepare(d):
    if (d / "protocol.json").exists():
        raise FileExistsError("Frozen extension protocol already exists")
    d.mkdir(parents=True, exist_ok=True)
    old = json.loads((original.RAW / "protocol.json").read_text())
    for name in ["records.csv", "test_records.csv", "alignment.json"]:
        shutil.copy2(original.RAW / name, d / name)
    rows = read_csv(d / "records.csv")
    pools = {role: {g: [r for r in rows if parent.group(r["gene"]) == g and r["split"] == role]
                    for g in parent.GROUPS} for role in ["train", "validation"]}
    candidates = [(2, ["cgre1338"]), (2, ["cgre4111"])]
    candidates += [(3, list(gs)) for gs in itertools.combinations(parent.GROUPS, 2)]
    tasks, manifests, counts, eligibility = {}, {}, [], []
    for tier, gs in candidates:
        budget = old["tiers"][str(tier)]
        available = {role: sum(len(pools[role][g]) for g in gs) for role in pools}
        feasible = available["train"] >= budget["n_train"] and available["validation"] >= budget["n_validation"]
        exception = tier == 2 and gs == ["cgre4111"]
        eligibility.append(dict(tier=tier, sources=" + ".join(gs), train_available=available["train"],
            validation_available=available["validation"], train_required=budget["n_train"],
            validation_required=budget["n_validation"], included=feasible or exception,
            reason="user-approved available-size exception" if exception else
                   "meets both budgets" if feasible else "insufficient train and/or validation records"))
        if not (feasible or exception):
            continue
        task = f"tier{tier}__added__" + "__".join(gs)
        n = min(available["train"], budget["n_train"])
        v = min(available["validation"], budget["n_validation"])
        sources = list(dict.fromkeys(r["gene"] for r in rows if parent.group(r["gene"]) in gs))
        label = " + ".join(gs) + (f" [n={n:,}; val={v:,}]*" if exception else "")
        tasks[task] = dict(kind="combination", sources=sources, source_groups=gs,
            targets=list(dict.fromkeys(r["gene"] for r in read_csv(d / "test_records.csv"))),
            n_train=n, n_validation=v, tier=tier, label=label, budget_exception=exception)
        for seed in old["seeds"]:
            manifest = []
            for role, size in [("train", n), ("validation", v)]:
                subset, _ = engine.allocate_balanced({g: pools[role][g] for g in gs}, size,
                                                     seed + (10000 if role == "validation" else 0))
                manifest += [dict(record_id=r["record_id"], gene=r["gene"], role=role) for r in subset]
                counts += [dict(task=task, seed=seed, role=role, gene=g, n=c)
                           for g, c in sorted(Counter(r["gene"] for r in subset).items())]
            path = d / "subsets" / task / f"{seed}.csv"
            write_csv(path, manifest)
            manifests[str(path.relative_to(d))] = digest(path)
    p = dict(tasks=tasks, seeds=old["seeds"], models=["mlp_small"], tiers=old["tiers"],
        mlp_settings=old["mlp_settings"], cnn_settings=old["cnn_settings"], manifests=manifests,
        dataset_sha256=digest(d / "records.csv"), tests_sha256=digest(d / "test_records.csv"),
        alignment_sha256=digest(d / "alignment.json"), source_hashes=hashes(),
        parent_protocol_sha256=digest(original.RAW / "protocol.json"),
        policy="Frozen original splits and labels; sampling without replacement; capped equal allocation. "
               "Matrix 2 cgre4111 uses all 4,928 train / 1,643 validation records by explicit user approval. "
               "Matrix 3 pairs must meet both original budgets; no test records are borrowed.")
    (d / "protocol.json").write_text(json.dumps(p, indent=2) + "\n")
    write_csv(d / "sample_counts.csv", counts)
    write_csv(d / "eligibility.csv", eligibility)
    configure(d)
    audit(d)
    jobs = [dict(task=t, seed=s) for t in tasks for s in old["seeds"]]
    write_csv(d / "jobs.csv", jobs)
    print(json.dumps(dict(rows=len(tasks), fits=len(jobs), eligibility=eligibility), indent=2))


def audit(d):
    p = json.loads((d / "protocol.json").read_text())
    assert p["parent_protocol_sha256"] == digest(original.RAW / "protocol.json")
    for name, key in [("records.csv", "dataset_sha256"), ("test_records.csv", "tests_sha256"),
                      ("alignment.json", "alignment_sha256")]:
        assert digest(d / name) == p[key] == digest(original.RAW / name)
    table = {r["record_id"]: r for r in read_csv(d / "records.csv")}
    for task in p["tasks"]:
        for seed in p["seeds"]:
            for r in read_csv(d / "subsets" / task / f"{seed}.csv"):
                assert table[r["record_id"]]["split"] == r["role"]
    engine.audit(d)


def run(a):
    configure(a.directory)
    p = json.loads((a.directory / "protocol.json").read_text())
    for name, key in [("test_records.csv", "tests_sha256"), ("alignment.json", "alignment_sha256")]:
        assert digest(a.directory / name) == p[key]
    if a.index is not None:
        job = read_csv(a.directory / "jobs.csv")[a.index]
        a.task, a.seed = job["task"], int(job["seed"])
    engine.run(a)


def finalize(d):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scripts.regression_metrics import metrics

    configure(d)
    audit(d)
    p = json.loads((d / "protocol.json").read_text())
    assert p["source_hashes"] == hashes()
    old = json.loads((original.RAW / "protocol.json").read_text())
    tasks = {**old["tasks"], **p["tasks"]}
    out, qc = [], []
    for task, spec in tasks.items():
        source = d if task in p["tasks"] else original.RAW
        for seed in p["seeds"]:
            folder = source / "fits" / task / "mlp_small" / str(seed)
            done = json.loads((folder / "complete.json").read_text())
            assert done["protocol_sha256"] == digest(source / "protocol.json")
            assert done["predictions_sha256"] == digest(folder / "predictions.csv")
            values = defaultdict(list)
            for r in read_csv(folder / "predictions.csv"):
                values[parent.group(r["gene"])].append(r)
            for gene in parent.TESTS:
                a = values[gene]
                out.append(dict(task=task, tier=spec["tier"], label=spec["label"], test_gene=gene, seed=seed,
                    **metrics([float(r["y_true"]) for r in a], [float(r["y_pred"]) for r in a])))
            if task in p["tasks"]:
                qc.append(dict(task=task, seed=seed, **done["qc"]))
    summary = []
    for task, spec in tasks.items():
        for gene in parent.TESTS:
            for metric in ["spearman", "pearson", "r2"]:
                vals = [r[metric] for r in out if r["task"] == task and r["test_gene"] == gene]
                assert len(vals) == 5 and np.isfinite(vals).all()
                summary.append(dict(task=task, tier=spec["tier"], test_gene=gene, metric=metric,
                                    mean=np.mean(vals), sd=np.std(vals, ddof=1)))
    # Verify that recomputation has not changed any previously published metric.
    existing = read_csv(PUB / "per_seed_metrics.csv")
    lookup = {(r["task"], str(r["seed"]), r["test_gene"]): r for r in out}
    for r in existing:
        new = lookup[r["task"], r["seed"], r["test_gene"]]
        for metric in ["spearman", "pearson", "r2"]:
            assert np.isclose(float(r[metric]), new[metric], atol=1e-12, rtol=0)
    write_csv(PUB / "per_seed_metrics.csv", out)
    write_csv(PUB / "summary.csv", summary)
    for name in ["protocol.json", "sample_counts.csv", "split_audit.csv", "eligibility.csv", "jobs.csv"]:
        shutil.copy2(d / name, PUB / ("extension_" + name))
    write_csv(PUB / "extension_training_qc.csv", qc)
    cmap = LinearSegmentedColormap.from_list("pink_blue", ["#BD4386", "#FAF8FA", "#2675AE"])
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    for tier in [2, 3]:
        names = [t for t, s in tasks.items() if s["tier"] == tier]
        names.sort(key=lambda t: (0 if tasks[t]["source_groups"] in [[g] for g in parent.SPECIES] else
                                 1 if t in p["tasks"] else 2))
        for metric in ["spearman", "pearson", "r2"]:
            lookup = {(r["task"], r["test_gene"]): r for r in summary if r["metric"] == metric}
            vals = np.array([[lookup[t, g]["mean"] for g in parent.TESTS] for t in names])
            best = np.round(vals, 2) == np.nanmax(np.round(vals, 2), axis=0)
            fig, ax = plt.subplots(figsize=(29, len(names) * .44 + 2.5), layout="constrained")
            im = ax.imshow(vals, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(parent.TESTS)), ["Black cgre" if g == "cgre_black_dots" else g for g in parent.TESTS])
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(names)), [tasks[t]["label"] for t in names])
            ax.set_ylabel("Training sources")
            for i, t in enumerate(names):
                for j, g in enumerate(parent.TESTS):
                    r = lookup[t, g]
                    ax.text(j, i, f"{r['mean']:.2f} ± {r['sd']:.3f}", ha="center", va="center",
                            color="black", fontweight="bold" if best[i, j] else "normal", fontsize=10)
            note = "\n* cgre4111: 4,928 train / 1,643 validation (available-size exception)" if tier == 2 else ""
            ax.set_title(f"MLP · {metric} · {old['tiers'][str(tier)]['n_train']:,} training sequences\nMean ± SD across five seeds" + note, pad=25)
            fig.colorbar(im, ax=ax, shrink=.5)
            for ext in ["png", "pdf"]:
                fig.savefig(PUB / f"matrix_{tier}_{metric}.{ext}", dpi=180, bbox_inches="tight")
            plt.close(fig)
    report = (PUB / "REPORT.md").read_text()
    report = report.replace("| 2 | 5,068 | 1,689 | 63 |", "| 2 | 5,068* | 1,689* | 65 |")
    report = report.replace("| 3 | 7,899 | 2,634 | 48 |", "| 3 | 7,899 | 2,634 | 56 |")
    report = report.replace("identical record IDs and manifests.", "original record IDs and manifests retained; added rows use new frozen manifests.")
    report = report.replace("- All combinations of WT, four artificial peaks and pooled Minis; matrices 1/2/3 start with singles/pairs/triples.",
        "- All combinations of WT, four artificial peaks and pooled Minis; the original matrices 1/2/3 start with singles/pairs/triples. Matrix 2 now also includes cgre1338 and cgre4111 singles; matrix 3 includes all eight feasible pairs.")
    marker = "## Slurm extension: additional singles and feasible pairs"
    if marker not in report:
        pairs = [s["label"] for s in p["tasks"].values() if s["tier"] == 3]
        section = (f"{marker}\n\n50 additional MLP fits completed through Slurm (10 rows × seeds 42–46). "
            "The 895 original task/seed evaluations are retained, giving 945 total. Architecture, hyperparameters, "
            "raw-log labels, and all ten held-out tests are unchanged.\n\n"
            "Matrix 2 adds **cgre1338** at 5,068 train / 1,689 validation and **cgre4111*** at "
            "**4,928 train / 1,643 validation**, its full available frozen splits. "
            "The starred cgre4111 row is an explicitly approved unequal-budget exception and is labeled in every matrix 2 figure. "
            "No test records are borrowed and no records are duplicated to fill a budget.\n\n"
            "Matrix 3 adds the following pairs, each meeting **7,899 train / 2,634 validation** independently:\n\n"
            + "\n".join(f"- {label}" for label in pairs) + "\n\n"
            "All 15 pairs of the six original source groups were checked; seven fail at least one budget and are excluded. "
            "Minis remain one pooled allocation group. Sampling retains capped equal allocation with shortage redistribution.\n\n"
            "[Extension protocol](extension_protocol.json) · [Pair eligibility and capacities](extension_eligibility.csv) · "
            "[Extension counts](extension_sample_counts.csv) · [Extension split audit](extension_split_audit.csv) · "
            "[Training QC](extension_training_qc.csv) · [Slurm provenance](extension_slurm.json)\n\n")
        report = report.replace("## Matrices\n", section + "## Matrices\n")
    report = report.replace("Test IDs are identical. Peak/Minis test labels also change;", "These differences cover only the original matched raw/scaled rows; the added rows have no scaled counterpart and are excluded. Test IDs are identical. Peak/Minis test labels also change;")
    (PUB / "REPORT.md").write_text(report)
    print(f"Published {len(tasks)} rows and {len(tasks) * 5} task/seed evaluations", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "run", "audit", "finalize"])
    ap.add_argument("--directory", type=Path, default=RAW)
    ap.add_argument("--index", type=int)
    ap.add_argument("--task")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--model", default="mlp_small")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    configure(args.directory)
    {"prepare": lambda: prepare(args.directory), "run": lambda: run(args),
     "audit": lambda: audit(args.directory), "finalize": lambda: finalize(args.directory)}[args.action]()
