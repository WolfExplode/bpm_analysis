"""Train the frame-level S1/S2 model on manual state sequences.

Run from the repository root:  python -m training.train_frame_model inputs
Requires PyTorch (uses CUDA when available); the engine runs the result with NumPy only.
Batches are built while the GPU trains on the previous one (pinned double buffers).

Recordings reserved by train_s1_classifier.held_out are never trained on. The remaining
recordings are split into folds by source (one uploader or series per fold, see
source_group), so out-of-fold probabilities come from a model that never heard that source.

--ephnogram ROOT adds ECG-labelled EPHNOGRAM windows (see training/ephnogram_frames.py)
to every model, as --ephnogram-share of each batch. --ephnogram-subjects limits them to
named subjects, so the others stay unheard for testing. They never enter the out-of-fold
probabilities, which cover manual recordings only.

Writes:
  pcg/engine/frame_model.npz          final model, trained on every non-reserved recording
  outputs/frame_model/oof.npz         out-of-fold probabilities per recording, for
                                      train_s1_classifier --frame-oof
  outputs/frame_model/report.json     frame and S1 event scores per fold and on reserved files
(--work changes the outputs/frame_model folder.)
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.train_s1_classifier import held_out
from pcg.engine.audio_preprocessing import preprocess_audio
from pcg.engine.config import DEFAULT_PARAMS
from pcg.engine.frame_model import CLASSES, FRAME_RATE, frame_inputs, predict_frames
from tools.migrate_manual_csvs import find_audio

LABELS = {"S1": 1, "S2": 2, "systole": 0, "diastole": 0}
IGNORE = -1
DILATIONS = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)
CACHE = Path("outputs/frame_model")


def source_group(path):
    """Recordings that probably share a person or channel get one key."""
    name = path.name
    handle = re.search(r"@([A-Za-z0-9_]+)", name)
    if handle:
        return "@" + handle.group(1).lower()
    if "remileith" in name.lower():
        return "remileith"
    if re.match(r"(\[rest\] )?#\d+ ", name):
        return "numbered-series"
    return name


def frame_labels(spans, n_frames):
    """Class per 10 ms frame; frames outside the annotated range or in noisy spans are ignored."""
    y = np.full(n_frames, IGNORE, dtype=np.int64)
    for a, b, kind in spans:
        lo, hi = int(round(a * FRAME_RATE)), int(round(b * FRAME_RATE))
        lo, hi = max(lo, 0), min(hi, n_frames)
        if hi > lo:
            y[lo:hi] = LABELS.get(kind, IGNORE)
    return y


def load_recording(path):
    key = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]
    cached = CACHE / "inputs" / f"{key}.npz"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        spans = [(float(r["start_sec"]), float(r["end_sec"]), r["state"]) for r in csv.DictReader(stream)]
    if cached.exists():
        with np.load(cached) as data:
            x = data["x"]
    else:
        wav = find_audio(path)
        if wav is None:
            raise ValueError(f"Missing recording for {path}")
        out = preprocess_audio(str(wav), dict(DEFAULT_PARAMS))
        x = frame_inputs(out[6], out[1])
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, x=x)
    return {"path": path, "x": x, "y": frame_labels(spans, len(x)), "spans": spans}


class FrameNet(nn.Module):
    def __init__(self, n_in, width=48, dilations=DILATIONS, dropout=0.1):
        super().__init__()
        self.dilations = dilations
        self.inp = nn.Conv1d(n_in, width, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in dilations)
        self.projs = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in dilations)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(width, len(CLASSES), 1)

    def forward(self, x):  # (B, F, T)
        x = torch.relu(self.inp(x))
        for conv, proj in zip(self.blocks, self.projs):
            x = x + proj(self.drop(torch.relu(conv(x))))
        return self.out(x)

    def export(self):
        def arr(t):
            return t.detach().cpu().numpy().astype(np.float32)
        w = {"in_w": arr(self.inp.weight), "in_b": arr(self.inp.bias),
             "out_w": arr(self.out.weight), "out_b": arr(self.out.bias),
             "dilations": np.array(self.dilations, dtype=np.int32)}
        for i, (conv, proj) in enumerate(zip(self.blocks, self.projs)):
            w[f"b{i}_w"], w[f"b{i}_b"] = arr(conv.weight), arr(conv.bias)
            w[f"b{i}_p"], w[f"b{i}_pb"] = arr(proj.weight), arr(proj.bias)
        return w


class _Sampler:
    """Random training crops from one model's recordings, driven by that model's seed."""

    def __init__(self, recordings, seed, extra=(), extra_share=0.0):
        self.rng = np.random.default_rng(seed)
        labelled = np.array([(r["y"] != IGNORE).sum() for r in recordings], dtype=float)
        self.pick = labelled / labelled.sum()
        if len(extra) and extra_share > 0:
            more = np.array([(r["y"] != IGNORE).sum() for r in extra], dtype=float)
            self.pick = np.concatenate((self.pick * (1 - extra_share), more / more.sum() * extra_share))
            recordings = list(recordings) + list(extra)
        self.recordings = recordings
        self.labelled_at = [np.flatnonzero(r["y"] != IGNORE) for r in recordings]

    def fill(self, xb, yb):
        rng, n_in, crop = self.rng, xb.shape[1], xb.shape[2]
        for b, r in enumerate(rng.choice(len(self.recordings), size=len(xb), p=self.pick)):
            rec = self.recordings[r]
            start = int(np.clip(rng.choice(self.labelled_at[r]) - rng.integers(crop), 0,
                                max(0, len(rec["y"]) - crop)))
            seg_x = rec["x"][start:start + crop].T
            seg_y = rec["y"][start:start + crop]
            xb[b, :, :seg_x.shape[1]] = seg_x
            yb[b, :len(seg_y)] = seg_y
            # Augment: spectral tilt and offset, and short frequency / time masks.
            xb[b] += (rng.normal(0, 0.3) * np.linspace(-1, 1, n_in) + rng.normal(0, 0.2, n_in))[:, None]
            f0 = rng.integers(n_in)
            xb[b, f0:f0 + rng.integers(0, 4)] = 0
            if rng.random() < 0.3:
                t0 = rng.integers(crop)
                xb[b, :, t0:t0 + rng.integers(5, 25)] = 0


def train_one(recordings, steps, seed, device, crop=1000, batch=32, extra=(), extra_share=0.0,
              loss_fn=nn.functional.cross_entropy):
    torch.manual_seed(seed)
    n_in = recordings[0]["x"].shape[1]
    net = FrameNet(n_in).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    weight = torch.tensor([1.0, 2.0, 2.0], device=device)
    sampler = _Sampler(recordings, seed, extra, extra_share)
    # Two pinned host buffers: the next batch is built while the GPU still trains on the
    # last one, instead of waiting for a blocking copy from pageable memory.
    cuda = torch.device(device).type == "cuda"
    buffers = [(torch.empty((batch, n_in, crop), dtype=torch.float32, pin_memory=cuda),
                torch.empty((batch, crop), dtype=torch.int64, pin_memory=cuda)) for _ in range(2)]
    copied = [None, None]
    net.train()
    for step in range(steps):
        xb, yb = buffers[step % 2]
        if copied[step % 2] is not None:
            copied[step % 2].synchronize()  # its previous copy to the GPU has finished
        x, y = xb.numpy(), yb.numpy()
        x.fill(0.0)
        y.fill(IGNORE)
        sampler.fill(x, y)
        xg, yg = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        if cuda:
            copied[step % 2] = torch.cuda.Event()
            copied[step % 2].record()
        loss = loss_fn(net(xg), yg, weight=weight, ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


def train(sets, steps, seeds, device, **kwargs):
    """One model per recording set; each has its own seed-driven batches and initial weights."""
    return [train_one(recordings, steps, seed, device, **kwargs) for recordings, seed in zip(sets, seeds)]


def s1_events(probabilities, threshold=0.5, min_gap=0.15):
    """S1 times (s) from frame probabilities: local maxima of P(S1) above threshold."""
    p = probabilities[:, 1]
    above = p >= threshold
    times = []
    start = None
    for i, flag in enumerate(np.append(above, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            times.append((start + int(np.argmax(p[start:i]))) / FRAME_RATE)
            start = None
    kept = []
    for t in times:
        if not kept or t - kept[-1] >= min_gap:
            kept.append(t)
    return np.array(kept)


def event_scores(predicted, spans, tolerance):
    """Greedy one-to-one S1 matching inside the annotated, non-noisy range."""
    truth = np.array(sorted((a + b) / 2 for a, b, kind in spans if kind == "S1"))
    lo, hi = min(a for a, _, _ in spans), max(b for _, b, _ in spans)
    keep = (predicted >= lo) & (predicted <= hi)
    for a, b, kind in spans:
        if kind == "noisy":
            keep &= ~((predicted >= a) & (predicted < b))
    predicted = predicted[keep]
    used = np.zeros(len(truth), dtype=bool)
    tp = 0
    for t in predicted:
        if not len(truth):
            break
        j = int(np.argmin(np.where(used, np.inf, np.abs(truth - t))))
        if not used[j] and abs(truth[j] - t) <= tolerance:
            used[j] = True
            tp += 1
    return tp, len(predicted) - tp, len(truth) - tp


def summarise(recordings, probabilities):
    frame_correct = frame_total = 0
    counts = {0.06: [0, 0, 0], 0.1: [0, 0, 0]}
    for rec, p in zip(recordings, probabilities):
        valid = rec["y"] != IGNORE
        frame_correct += int((p.argmax(axis=1)[valid] == rec["y"][valid]).sum())
        frame_total += int(valid.sum())
        events = s1_events(p)
        for tol, c in counts.items():
            for k, v in enumerate(event_scores(events, rec["spans"], tol)):
                c[k] += v
    out = {"files": len(recordings), "frame_accuracy": frame_correct / max(1, frame_total)}
    for tol, (tp, fp, fn) in counts.items():
        out[f"s1_f1_{int(tol * 1000)}ms"] = 2 * tp / max(1, 2 * tp + fp + fn)
    return out


def predict(net, x, device):
    with torch.no_grad():
        logits = net(torch.from_numpy(x.T[None]).to(device))[0].T
        return torch.softmax(logits, dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("pcg/engine/frame_model.npz"))
    parser.add_argument("--work", type=Path, default=CACHE, help="folder for oof.npz and report.json")
    parser.add_argument("--ephnogram", type=Path, default=None, help="EPHNOGRAM root (adds ECG-labelled windows)")
    parser.add_argument("--ephnogram-subjects", default="", help="comma-separated subject IDs (default: all)")
    parser.add_argument("--ephnogram-share", type=float, default=0.5, help="share of each batch from EPHNOGRAM")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extra, subjects = [], None
    if args.ephnogram is not None:
        from training.ephnogram_frames import load_windows
        subjects = {s.strip() for s in args.ephnogram_subjects.split(",") if s.strip()} or None
        extra = load_windows(str(args.ephnogram), subjects)
        print(f"EPHNOGRAM: {len(extra)} windows from {len({w['subject'] for w in extra})} subjects")
    share = args.ephnogram_share if extra else 0.0
    extra_subjects, extra_windows = sorted({w["subject"] for w in extra}), len(extra)

    paths = sorted(args.root.rglob("*_manual_state_se*.csv"))
    reserved = held_out(paths)
    recordings = [load_recording(p) for p in paths]
    train_set = [r for r in recordings if r["path"] not in reserved]
    test_set = [r for r in recordings if r["path"] in reserved]

    # Assign whole sources to folds, largest first, to the fold with the fewest frames.
    groups = {}
    for r in train_set:
        groups.setdefault(source_group(r["path"]), []).append(r)
    fold_of, load = {}, [0] * args.folds
    for g in sorted(groups, key=lambda g: (-sum(len(r["x"]) for r in groups[g]), g)):
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += sum(len(r["x"]) for r in groups[g])

    report = {"device": device, "steps": args.steps, "folds": [],
              "ephnogram_windows": extra_windows, "ephnogram_subjects": extra_subjects,
              "ephnogram_share": share}
    # One model per fold (trained without that fold, scoring it) plus the final model.
    held_sets = [[r for r in train_set if fold_of[source_group(r["path"])] == k] for k in range(args.folds)]
    sets = [[r for r in train_set if fold_of[source_group(r["path"])] != k] for k in range(args.folds)]
    seeds = [args.seed + k for k in range(args.folds)]
    nets = train(sets + [train_set], args.steps, seeds + [args.seed + 100], device, extra=extra, extra_share=share)
    del extra

    oof = {}
    for k, held in enumerate(held_sets):
        probs = [predict(nets[k], r["x"], device) for r in held]
        for r, p in zip(held, probs):
            oof[str(r["path"])] = p
        scores = summarise(held, probs)
        scores["sources"] = sorted({source_group(r["path"]) for r in held})
        report["folds"].append(scores)
        print(f"fold {k}: {json.dumps({a: b for a, b in scores.items() if a != 'sources'})}")
    report["out_of_fold"] = summarise(train_set, [oof[str(r["path"])] for r in train_set])
    print("out-of-fold:", json.dumps(report["out_of_fold"]))

    weights = nets[-1].export()
    np.savez_compressed(args.output, **weights)
    # Score reserved recordings with the exported NumPy inference, as the engine will run it.
    report["reserved"] = summarise(test_set, [predict_frames(r["x"], weights) for r in test_set])
    print("reserved:", json.dumps(report["reserved"]))

    args.work.mkdir(parents=True, exist_ok=True)
    names = sorted(oof)
    np.savez_compressed(args.work / "oof.npz", names=np.array(names), **{f"p{i}": oof[n] for i, n in enumerate(names)})
    (args.work / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
