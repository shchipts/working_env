import csv
import math
from collections import Counter, defaultdict
from time import perf_counter
from statistics import mean

import torch
import yaml

from ..data.mixture import Mixture
from ..data.dataset import Samples
from ..data.reader import regions, selection_plan, split
from ..data.sampling import windows
from ..evaluation.validation import evaluate
from ..models.chartline import ChartLine
from .checkpoint import directory, save
from .losses import losses


def rate(c, step):
    peak = c["learning_rate"]
    if not c["scheduler"]:
        return peak
    warm = c["warmup_updates"]
    if step < warm:
        return 1e-5 + (peak - 1e-5) * (step + 1) / warm
    phase = (step - warm) / max(1, c["max_updates"] - warm - 1)
    return 3e-6 + (peak - 3e-6) * (1 + math.cos(math.pi * phase)) / 2


def save_styles(folder, step, plan, details):
    grouped = defaultdict(list)
    for key, metrics in details:
        grouped[plan[key][1]].append(metrics)
    with (folder / "validation_by_style.csv").open(
        "a", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)
        names = list(details[0][1])
        if f.tell() == 0:
            writer.writerow(["update", "visual_style", "windows", *names])
        for style, rows in sorted(grouped.items()):
            means = [sum(row[k] for row in rows) / len(rows) for k in names]
            writer.writerow([step, style, len(rows), *means])


def grouped_metrics(details, plan, training_images):
    groups = defaultdict(list)
    styles = defaultdict(list)
    for k, row in details:
        groups["shared" if k[0] in training_images else "unseen"].append(row)
        styles[plan[k][1]].append(row)
    names = details[0][1]
    groups["style"] = [
        {name: mean(r[name] for r in rows) for name in names}
        for rows in styles.values()
    ]
    return {
        f"{group}_{name}": mean(r[name] for r in rows)
        for group, rows in groups.items()
        for name in names
    }


def train(c, resume=False, finetune=None, *, session_start=None):
    start = perf_counter() if session_start is None else session_start
    deadline = start + c.get("session_hours", math.inf) * 3600
    seen = Counter()
    training_s = validation_s = 0.0

    if resume and finetune:
        raise ValueError("Choose resume or finetune")
    folder = directory(c)
    folder.mkdir(exist_ok=True, parents=True)
    last = folder / "last.pt"
    if last.exists() and not resume:
        raise FileExistsError("Use resume=True or change run")
    torch.manual_seed(c["seed"])
    plan = selection_plan(c) if c.get("manual_split") else None
    reg = regions(c)
    train_keys, val_keys = split(c, reg, plan)
    mixture = Mixture(c, reg, train_keys, plan) if c.get("sampling_mix") else None

    def epoch_items(epoch):
        return mixture.epoch(epoch) if mixture else windows(c, reg, train_keys, epoch)

    data = Samples(c, reg)
    validation = windows(c, reg, val_keys)
    device = c["device"]
    amp = c["mixed_precision"] and device == "cuda"
    model = ChartLine(c).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step = epoch = offset = 0
    best = -1.0
    if resume or finetune:
        state = torch.load(
            last if resume else finetune, map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model"])
        if resume:
            if (train_keys, val_keys) != state["split"]:
                raise ValueError("Dataset split changed")
            if plan != state.get("selection_plan"):
                raise ValueError("Selection or visual styles changed")
            for k, v in state["config"].items():
                if c.get(k) != v and k not in (
                    "max_updates",
                    "validation_interval",
                    "output_dir",
                    "selection",
                    "geometry",
                    "session_hours",
                    "data_dir",
                ):
                    raise ValueError(f"{k} changed. Use a new run for fine-tuning.")
            if mixture:
                if mixture.target != state.get("sampling_target"):
                    raise ValueError("Sampling distribution changed")
                seen.update(state["sample_counts"])
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            step, epoch, offset, best = state["progress"]
            torch.set_rng_state(state["rng"])
            if amp:
                torch.cuda.set_rng_state(state["cuda_rng"])
    (folder / "config.yaml").write_text(yaml.safe_dump(c), encoding="utf-8")
    with (folder / "split.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "zone_id", "partition"])
        for label, keys in [("train", train_keys), ("validation", val_keys)]:
            writer.writerows((i, z, label) for i, z in keys)
    if plan:
        with (folder / "selection_snapshot.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "zone_id", "split", "visual_style"])
            writer.writerows((*k, *plan[k]) for k in sorted(plan))
    items = epoch_items(epoch)
    if not items:
        raise ValueError("Empty training split")
    print(
        len(items), "training windows per epoch,", len(validation), "validation windows"
    )
    initial_step = step
    while step < c["max_updates"]:
        tick = perf_counter()
        model.train()
        if offset == len(items):
            epoch += 1
            offset = 0
            items = epoch_items(epoch)
        batch = items[offset : offset + c["effective_batch_size"]]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr = rate(c, step)
        totals = {}
        for item in batch:
            image, g, *_ = data[item]
            with torch.autocast(device, enabled=amp):
                out = model(image.to(device))
            terms = losses(out, g.to(device), c)
            scaler.scale(sum(terms.values()) / len(batch)).backward()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0) + value.detach() / len(batch)
            del out, terms
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), c["clip_grad"], error_if_nonfinite=not amp
        )
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        training_s += perf_counter() - tick
        if scaler.get_scale() < scale:
            if perf_counter() >= deadline:
                raise RuntimeError(
                    "Time exhausted during AMP overflow. Use the latest saved checkpoint."
                )
            continue
        if mixture:
            seen.update(plan[k][1] for k, _ in batch)
        offset += len(batch)
        step += 1
        if step == 1 or step % 10 == 0:
            progress = ""
            if mixture:
                elapsed = perf_counter() - start
                remaining = (
                    (training_s + validation_s)
                    * (c["max_updates"] - step)
                    / (step - initial_step)
                )
                progress = f"elapsed {elapsed / 3600:.2f}h, estimated remaining to target {remaining / 3600:.2f}h"
            print(
                "update",
                step,
                "loss",
                float(sum(totals.values())),
                progress,
                flush=True,
            )
        if (
            step % c["validation_interval"]
            and step != c["max_updates"]
            and perf_counter() < deadline
        ):
            continue
        tick = perf_counter()
        details = [] if plan else None
        metrics = evaluate(
            model, data, validation, c, folder / f"validation_{step:06}.png", details
        )
        validation_s += perf_counter() - tick
        if mixture:
            metrics.update(grouped_metrics(details, plan, {k[0] for k in train_keys}))
            metrics.update(
                session_train_s=training_s,
                session_validation_s=validation_s,
                elapsed_s=perf_counter() - start,
            )
            mixture.report(folder, seen)
        row = dict(
            update=step,
            epoch=epoch + 1,
            lr=lr,
            **{k: float(v.detach()) for k, v in totals.items()},
            **metrics,
        )
        print(row, flush=True)
        improved = metrics["instance_score"] > best
        best = max(best, metrics["instance_score"])
        snapshot = dict(
            config=c,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
            progress=(step, epoch, offset, best),
            split=(train_keys, val_keys),
            selection_plan=plan,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if amp else None,
        )
        if mixture:
            snapshot.update(sampling_target=mixture.target, sample_counts=dict(seen))
        save(last, snapshot)
        if step in c.get("milestones", []):
            save(folder / f"checkpoint_{step:06}.pt", snapshot)
        if improved:
            save(folder / "best.pt", snapshot)
        if plan:
            save_styles(folder, step, plan, details)
        with (folder / "history.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if perf_counter() >= deadline:
            print(
                "Session budget reached. Final validation and checkpoint completed.",
                flush=True,
            )
            break
    return folder
