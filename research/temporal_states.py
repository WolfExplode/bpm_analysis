"""Learn a three-state temporal refinement from out-of-fold acoustic probabilities."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from pcg.engine import frame_model as fm
from . import state_baseline as state
from . import unified_partial as base
from .noise_study import fp

OUT = Path("outputs/temporal_states")
DILATIONS = {
    "temporal": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1, 2, 4),
    "local": (1,) * 13,
}


def features(probs):
    """Expose both frame probabilities and distinctions between low probabilities."""
    return np.column_stack((probs, np.log(np.maximum(probs, 1e-12)) / 10)).astype(np.float32)


def training_data():
    for path, manual, ref in base.sources():
        q = np.load(base.OUT / (path.stem + ".npy"))
        spans = fp.manual._load_annotation_states(ref) if manual else fp.circor.load_tsv(ref)
        yield features(q), base.frame_targets(spans, len(q), manual)


def crop_indices(anchors, starts, ends, offsets):
    """Index within the anchor recording only. The first row holds padding."""
    positions = anchors[:, None] + offsets
    inside = (positions >= starts[:, None]) & (positions < ends[:, None])
    return (positions + 1) * inside


def train(name, steps=3500):
    fit(name, list(training_data()), DILATIONS[name], OUT, steps)


def fit(name, rows, dilations, output, steps=3500):
    import torch
    from training.train_frame_model import FrameNet

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    xs, ys = zip(*rows)
    channels = xs[0].shape[1]
    lengths = np.array(list(map(len, ys)))
    x = torch.as_tensor(np.vstack([np.zeros((1, channels), np.float32), *xs]), device=device)
    y = torch.as_tensor(np.concatenate(([-1], *ys)), device=device)
    bounds = torch.as_tensor(np.r_[0, lengths.cumsum()], device=device)
    records = torch.as_tensor(np.repeat(np.arange(len(ys)), lengths), device=device)
    valid = torch.where(y[1:] >= 0)[0]
    print(name, device, len(ys), len(valid), flush=True)
    net = FrameNet(channels, width=32, dilations=dilations).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002, total_steps=steps, pct_start=0.1)
    weight = torch.ones(3, device=device)
    batch, length = 16, 2048
    offsets = torch.arange(length, device=device)
    for step in range(steps):
        anchors = valid[torch.randint(len(valid), (batch,), device=device)]
        r = records[anchors]
        shift = torch.randint(length, (batch, 1), device=device)
        idx = crop_indices(anchors, bounds[r], bounds[r + 1], offsets - shift)
        # Hide random blocks during training to encourage recovery from context.
        keep = torch.rand(batch, length // 16, device=device) >= 0.05
        inputs = x[idx] * keep.repeat_interleave(16, dim=1)[:, :, None]
        logits = net(inputs.transpose(1, 2))
        loss = base.partial_loss(logits, y[idx], weight=weight, ignore_index=-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(name, step + 1, loss.item(), flush=True)
    net.eval()
    weights = net.export()
    with torch.no_grad():
        sample = xs[0][:4096]
        pred = net.cpu()(torch.from_numpy(sample.T[None]))[0].T.softmax(dim=1).numpy()
        np.testing.assert_allclose(fm.predict_frames(sample, weights), pred, atol=2e-5)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / f"{name}.npz", **weights)


@lru_cache(None)
def load(name):
    with np.load(OUT / f"{name}.npz") as z:
        return dict(z)


def refine(probs, name="temporal"):
    if not len(probs):
        return probs.copy()
    return fm.predict_frames(features(probs), load(name))


def analyze(wav, name="temporal"):
    """Return unfiltered state runs for the entire recording."""
    initial = state.probabilities(wav, base.load("frames"))
    return state.states(refine(initial, name))


def predictions(spec, probs):
    # The benchmark's shipped model probabilities are for the production control only.
    initial = fm.predict_frames(spec, base.load("frames"))
    pred = {"direct": state.centers(state.states(initial))}
    for name in DILATIONS:
        pred[name] = state.centers(state.states(refine(initial, name)))
    return pred


if __name__ == "__main__":
    for model in DILATIONS:
        train(model)
