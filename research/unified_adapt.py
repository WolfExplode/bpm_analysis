"""Refine frame probabilities using acoustic profiles inferred separately in each recording."""

import argparse
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import softmax

from . import unified_partial as base
from . import unified_check as uc
from . import unified_s2 as s2
from .noise_study import fp

OUT = Path("outputs/unified_adapt")
MODELS = ("partial", "calibrated", "adaptive")
FOLLOWUP = ("similarity", "phase_only")


def profiles(spec, probs):
    """Soft class means over the recording and nearby frames, excluding the sound being scored."""
    rate = fp.fm.FRAME_RATE
    t = np.arange(len(spec))
    gap = round(0.12 * rate)
    left, right = np.maximum(t - gap, 0), np.minimum(t + gap + 1, len(t))
    radius = 6 * rate
    start, end = np.maximum(t - radius, 0), np.minimum(t + radius + 1, len(t))
    # Smooth each frequency channel and normalize the spectral shape.
    sound = uniform_filter1d(spec, size=5, axis=0, mode="nearest")
    norm = np.linalg.norm(sound, axis=1, keepdims=True)
    sound = sound / np.maximum(norm, 1e-6)
    out = []
    for p in probs.T:
        weights = p[:, None].astype(float) ** 2
        sums = np.zeros((len(p) + 1, sound.shape[1] + 1))
        np.cumsum(weights * np.column_stack((sound, np.ones(len(p)))), axis=0, out=sums[1:])
        for local in (False, True):
            # Chunk the gathers so long recordings do not require multiple full template arrays.
            stats = np.empty((len(t), 3), np.float32)
            for i in range(0, len(t), 8192):
                k = slice(i, i + 8192)
                total = sums[left[k]] - sums[right[k]]
                total += sums[end[k]] - sums[start[k]] if local else sums[-1]
                mass = np.maximum(total[:, -1], 0)
                template = total[:, :-1] / (mass[:, None] + 1)
                stats[k, 0] = np.einsum("ij,ij->i", sound[k], template)
                stats[k, 1] = np.linalg.norm(template, axis=1)
                stats[k, 2] = np.log1p(mass)
            out.append(stats)
    return np.column_stack(out)


def features(spec, probs):
    return np.column_stack((probs, profiles(spec, probs))).astype(np.float32)


def mask_profiles(x, name):
    if name == "calibrated":
        x[:, 3:] = 0
    elif name == "similarity":
        x[:, 4::3] = 0
        x[:, 5::3] = 0


def train(followup):
    import torch
    from torch import nn

    xs, ys = [], []
    for path, manual, ref in base.sources():
        probs = np.load(base.OUT / (path.stem + ".npy"))
        spans = fp.manual._load_annotation_states(ref) if manual else fp.circor.load_tsv(ref)
        y = base.frame_targets(spans, len(probs), manual)
        with np.load(path) as d:
            xs.append(features(d["spec"], probs)[y >= 0])
        ys.append(y[y >= 0])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.vstack(xs), device=device)
    y = torch.as_tensor(np.concatenate(ys), device=device)
    print(device, x.shape, torch.bincount(y), flush=True)
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    logits = x[:, :3].clamp_min(1e-12).log()
    x = (x - mean) / scale
    weight = torch.tensor([1.0, 2.0, 2.0], device=device)
    for name in ("similarity",) if followup else MODELS[1:]:
        torch.manual_seed(42)
        # Same architecture, initial weights and minibatches. Mask profiles for the control.
        inputs = x.clone()
        mask_profiles(inputs, name)
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 3)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for epoch in range(10):
            for j in torch.randperm(len(x), device=device).split(8192):
                pred = logits[j] + model(inputs[j])
                loss = base.partial_loss(pred, y[j], weight=weight, ignore_index=-1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        arrays = [mean, scale, model[0].weight.T, model[0].bias, model[2].weight.T, model[2].bias]
        np.savez(
            OUT / f"{name}.npz",
            **{k: v.detach().cpu().numpy() for k, v in zip(("mean", "scale", "w", "b", "v", "c"), arrays, strict=True)},
        )
        print(name, loss.item(), flush=True)


@lru_cache(None)
def load(name):
    with np.load(OUT / f"{name}.npz") as data:
        return dict(data)


def refine(x, name):
    d = load("adaptive" if name == "phase_only" else name)
    z = (x - d["mean"]) / d["scale"]
    mask_profiles(z, name)
    adjustment = np.tanh(z @ d["w"] + d["b"]) @ d["v"] + d["c"]
    logits = np.log(np.maximum(x[:, :3], 1e-12)) + adjustment
    if name == "phase_only":
        sounds = x[:, 1:3].sum(axis=1, keepdims=True)
        return np.column_stack((x[:, 0], sounds * softmax(logits[:, 1:], axis=1)))
    return softmax(logits, axis=1)


def detect(raw, env, sr, probs, spec, variants=MODELS):
    initial = fp.fm.predict_frames(spec, base.load("frames"))
    if initial is None:
        for name in variants:
            yield name, raw[:0], []
        return
    x = features(spec, initial)
    for name in variants:
        q = initial if name == "partial" else refine(x, name)
        yield name, *base.decode(raw, env, sr, q, spec)


def report():
    import pandas as pd

    parts = []
    keys = ["group", "record", "tolerance"]
    metrics = ["tp", "fn", "fp", "flip"]
    for stage in ("manual", "circor", "public"):
        data = pd.read_csv(OUT / f"{stage}.csv")
        old = pd.read_csv(base.OUT / f"{stage}.csv")

        def indexed(rows):
            return rows.set_index(keys + ["model"], verify_integrity=True)[metrics].sort_index()

        pd.testing.assert_frame_equal(indexed(old), indexed(data[data.model.isin(["baseline", "partial"])]))
        followup = pd.read_csv(OUT / "followup" / f"{stage}.csv")
        pd.testing.assert_frame_equal(
            indexed(old[old.model == "baseline"]), indexed(followup[followup.model == "baseline"])
        )
        data = pd.concat([data, followup[followup.model != "baseline"]], ignore_index=True)
        expected = {"baseline", *MODELS, *FOLLOWUP}
        indexed(data)
        if set(data.model) != expected or not (data.groupby(keys).size() == len(expected)).all():
            raise ValueError("Incomplete comparisons")
        if stage == "public":
            # Cross-check both evaluation paths on the same CirCor S1 recordings.
            duplicate = data[data.group == "circor"].copy()
            duplicate["record"] = duplicate.record.str.split("/").str[-1]
            pd.testing.assert_frame_equal(indexed(duplicate), indexed(parts[1][parts[1].group == "circor"]))
            data = data[data.group != "circor"]
        parts.append(data)
    data = pd.concat(parts, ignore_index=True)
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance", "model"])[metrics + ["errors"]].sum()
    totals.to_csv("research/reports/unified-adapt.csv")
    print(totals.errors.unstack().to_string())
    for group in ("outside", "irregular", "tempo", "circor", "circor_s2", "circor_phase", "group_f"):
        for tol in (60, 100):
            rows = data[(data.group == group) & (data.tolerance == tol)]
            metric = "flip" if group == "circor_phase" else "errors"
            scores = rows.pivot(index="record", columns="model", values=metric)
            if group.startswith("circor"):
                scores = scores.groupby(scores.index.str.split("_").str[0]).sum()
            draws = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
            for model in ("adaptive", *FOLLOWUP):
                for control in ("baseline", "partial", "calibrated"):
                    delta = (scores[model] - scores[control]).to_numpy()
                    print(
                        group,
                        tol,
                        model,
                        control,
                        len(scores),
                        delta.sum(),
                        (delta < 0).sum(),
                        (delta > 0).sum(),
                        np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "manual", "circor", "public", "report"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    output = OUT / "followup" if args.followup else OUT
    output.mkdir(parents=True, exist_ok=True)
    variants = FOLLOWUP if args.followup else MODELS
    detector = partial(detect, variants=variants)
    if args.stage == "train":
        train(args.followup)
    elif args.stage == "circor":
        s2.evaluate_circor(args.workers, output, partial(s2.circor, detector=detector))
    elif args.stage == "report":
        report()
    else:
        worker = (
            partial(uc.manual, detector=detector, s1_only=True)
            if args.stage == "manual"
            else partial(uc.public, detector=detect, variants=variants)
        )
        uc.evaluate(args.stage, args.workers, output=output, worker=worker)


if __name__ == "__main__":
    main()
