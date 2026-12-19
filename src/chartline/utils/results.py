"""Inspect saved artifacts without running inference."""

import csv
import zipfile
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import yaml
from IPython.display import Image, Markdown, display


def show_training(folder):
    display(Markdown(f"## {folder.name}"))
    history = folder / "history.csv"
    if not history.exists():
        raise FileNotFoundError(
            f"Check the run or wait for the first validation: {history}"
        )
    with history.open(newline="", encoding="utf-8-sig") as f:
        rows = [
            {k: float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
            if all(row.values())
        ]
    if not rows:
        raise ValueError("No complete validation rows yet. Rerun after validation.")
    best = max(rows, key=lambda row: row["instance_score"])
    latest = rows[-1]
    table = ["|Metric|Best|Latest|", "|---|---:|---:|"]
    for key in best:
        table.append(f"|{key}|{best[key]:.5g}|{latest[key]:.5g}|")
    display(Markdown(chr(10).join(table)))
    for path in (folder / "best.pt", folder / "last.pt"):
        print(
            path,
            f"{path.stat().st_size / 2**20:.1f} MiB" if path.exists() else "missing",
        )
    groups = [
        ("Mask quality", ["instance_score", "combined_dice", "semantic_dice"]),
        ("Combined mask", ["precision", "recall"]),
        ("Training losses", ["instance", "semantic", "existence"]),
        ("Validation loss", ["val_loss"]),
        ("Curve count error", ["count_error"]),
        ("Learning rate", ["lr"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for ax, (title, names) in zip(axes.flat, groups):
        for name in names:
            ax.plot(
                [r["update"] for r in rows], [r[name] for r in rows], ".-", label=name
            )
        ax.axvline(best["update"], color="gray", linestyle=":", zorder=0)
        ax.set(title=title, xlabel="Optimizer update")
        ax.grid(alpha=0.25)
        if len(names) > 1:
            ax.legend()
    for ax in axes[0]:
        ax.set_ylim(-0.02, 1.02)
    fig.savefig(folder / "learning_curves.png")
    plt.show()
    plt.close(fig)
    updates = [
        int(best["update"]),
        int(latest["update"]),
    ]  # Or choose specific updates.
    for step in dict.fromkeys(updates):
        path = folder / f"validation_{step:06}.png"
        print(path.name)
        if path.exists():
            display(Image(filename=str(path)))
        else:
            print("Image unavailable for this update.")


def backup_training(folder, backup_dir):
    if backup_dir is not None:
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        files = [
            folder / name
            for name in (
                "best.pt",
                "last.pt",
                "config.yaml",
                "split.csv",
                "history.csv",
            )
        ]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
        archive = backup_dir / f"{folder.name}_{datetime.now():%Y%m%d_%H%M%S}.zip"
        with zipfile.ZipFile(archive, "x") as z:
            for path in files + sorted(folder.glob("validation_*.png")):
                z.write(path, f"{folder.name}/{path.name}")
        print("Saved", archive.resolve())


METRICS = (
    "instance_score",
    "combined_dice",
    "semantic_dice",
    "precision",
    "recall",
    "count_error",
    "inference_time",
)


def table(records, columns):
    lines = ["|" + "|".join(columns) + "|", "|" + "---|" * len(columns)]
    for row in records:
        values = []
        for key in columns:
            x = row[key]
            if key in METRICS or key == "relative_position":
                x = f"{float(x):.4f}" if x != "" else "—"
            values.append(str(x).replace("|", "&#124;"))
        lines.append("|" + "|".join(values) + "|")
    display(Markdown("\n".join(lines)))


def show_predictions(outputs, experiments, window_selection="worst_5"):
    summaries = []
    for name in experiments:
        folder = outputs / name
        path = folder / "metrics.csv"
        if not path.exists():
            print("No completed results for", name)
            continue
        info = yaml.safe_load((folder / "experiment.yaml").read_text(encoding="utf-8"))
        with path.open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        case = info["case"]
        display(Markdown(f"## {name} · {case['description']}"))
        print(
            "Model",
            info["model_run"],
            info["checkpoint"],
            "update",
            info["model_update"],
            "image",
            case["image_id"],
            "zone",
            case["zone_id"],
        )
        table(
            records,
            [
                "window_id",
                "relative_position",
                "y_start",
                "y_end",
                "training_overlap",
                "included",
                "n_true",
                "n_pred",
                *METRICS,
            ],
        )
        eligible = [r for r in records if int(r["included"])]
        summaries.append(
            dict(
                experiment_id=name,
                description=case["description"],
                model_run=info["model_run"],
                model_update=info["model_update"],
                windows=len(records),
                included=len(eligible),
                **{
                    k: mean(float(r[k]) for r in eligible) if eligible else ""
                    for k in METRICS
                },
            )
        )
        if window_selection == "all":
            chosen = records
        elif window_selection == "worst_5":
            chosen = sorted(records, key=lambda r: float(r["instance_score"]))[:5]
        elif isinstance(window_selection, list):
            chosen = [r for r in records if int(r["window_id"]) in window_selection]
        else:
            raise ValueError("Choose all, worst_5 or a list of window IDs")
        for r in chosen:
            png = folder / "visualizations" / f"window_{int(r['window_id']):04d}.png"
            print(
                name, png.stem, "instance score", round(float(r["instance_score"]), 4)
            )
            if png.exists():
                display(Image(filename=str(png)))
            else:
                print("Missing", png)
    if summaries:
        display(Markdown("## Selected experiments"))
        table(summaries, list(summaries[0]))
        with (outputs / "experiments_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
