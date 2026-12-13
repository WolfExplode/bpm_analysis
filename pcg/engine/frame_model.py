"""Frame-level S1 / S2 probabilities from the band-passed analysis audio.

A small dilated convolutional network labels every 10 ms frame as S1, S2 or neither,
from a log spectrogram of the 25-295 Hz band. It gives the S1 classifier evidence from
how each candidate sounds, which the envelope alone does not carry. Weights are trained by
benchmarking/train_frame_model.py (PyTorch) and stored as plain arrays; inference here is
NumPy only.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

FRAME_RATE = 100           # frames per second
WINDOW_SEC = 64 / 600      # STFT window, about 107 ms
BAND_HZ = (25.0, 295.0)
CLASSES = ("other", "S1", "S2")
MODEL_PATH = Path(__file__).with_name("frame_model.npz")


def frame_inputs(audio, sample_rate):
    """Per-recording normalised log spectrogram, one row per 10 ms frame (frame t is at t / 100 s)."""
    audio = np.asarray(audio, dtype=np.float64)
    hop = sample_rate / FRAME_RATE
    if abs(hop - round(hop)) > 1e-9:
        raise ValueError(f"sample rate {sample_rate} Hz is not a multiple of {FRAME_RATE} Hz")
    hop = int(round(hop))
    n_fft = int(round(WINDOW_SEC * sample_rate))
    n_frames = int(np.ceil(len(audio) / hop))
    if n_frames == 0:
        return np.zeros((0, 0), dtype=np.float32)
    padded = np.pad(audio, (n_fft // 2, n_fft // 2 + hop * n_frames), mode="constant")
    frames = sliding_window_view(padded, n_fft)[::hop][:n_frames]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    log_power = np.log(spectrum[:, band] ** 2 + 1e-12)
    # Recording gain and microphone response differ widely; remove them per frequency bin.
    centre = np.median(log_power, axis=0)
    spread = np.subtract(*np.percentile(log_power, [75, 25], axis=0)) / 1.35
    return ((log_power - centre) / np.maximum(spread, 0.5)).astype(np.float32)


def _conv(x, weight, bias, dilation):
    """'Same' zero-padded 1-D convolution over time. x: (T, C_in), weight: (C_out, C_in, K)."""
    k = weight.shape[2]
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((pad, pad), (0, 0)))
    out = np.broadcast_to(bias, (len(x), len(bias))).astype(np.float32, copy=True)
    for j in range(k):
        out += xp[j * dilation: j * dilation + len(x)] @ weight[:, :, j].T
    return out


@lru_cache(maxsize=1)
def _weights():
    if not MODEL_PATH.exists():
        return None
    with np.load(MODEL_PATH, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def available():
    return _weights() is not None


def predict_frames(features, weights=None):
    """Class probabilities (T, 3) in CLASSES order for normalised frame features."""
    w = weights if weights is not None else _weights()
    if w is None or len(features) == 0:
        return None
    x = np.maximum(0, _conv(features, w["in_w"], w["in_b"], 1))
    for i, dilation in enumerate(w["dilations"]):
        y = np.maximum(0, _conv(x, w[f"b{i}_w"], w[f"b{i}_b"], int(dilation)))
        x = x + _conv(y, w[f"b{i}_p"], w[f"b{i}_pb"], 1)
    logits = _conv(x, w["out_w"], w["out_b"], 1)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def analyse_frames(audio, sample_rate):
    """Share the normalised spectrum between the network and recording adaptation."""
    if not available() or audio is None or len(audio) == 0:
        return None, None
    features = frame_inputs(audio, sample_rate)
    return predict_frames(features), features


def frame_probabilities(audio, sample_rate):
    """S1 / S2 / other probabilities per 10 ms frame, or None without a model."""
    return analyse_frames(audio, sample_rate)[0]


def _s2_support(frames, first, second, probabilities):
    """Learn S1-to-S2 delay and spread from confident pairs in this recording."""
    # Each index is a 10 ms frame. Only use S2s inside a complete cycle.
    following = np.minimum(second.searchsorted(first[:-1]), len(second) - 1)
    delay = second[following] - first[:-1]
    cycle = np.diff(first)
    # A single delay template is unreliable across a large change of tempo.
    slow, fast = np.percentile(cycle, [90, 10])
    if slow > 1.25 * fast:
        return np.zeros(len(frames))
    valid = (delay >= 12) & (delay <= 42) & (delay < cycle - 8) & (cycle <= 150)
    if valid.sum() < 4:
        return np.zeros(len(frames))
    lag = np.median(delay[valid])
    deviation = np.median(np.abs(delay[valid] - lag))
    width = np.clip(2 * deviation + 2, 4, 9)
    offsets = np.arange(10, 46)
    weights = np.exp(-0.5 * ((offsets - lag) / width) ** 2)
    positions = frames[:, None] + offsets
    evidence = probabilities[np.minimum(positions, len(probabilities) - 1), 2]
    support = np.max(evidence * (positions < len(probabilities)) * weights, axis=1)
    return np.where(frames + lag < len(probabilities), support - 0.45, 0) * valid.mean()


def recording_evidence(times, features, probabilities):
    """Bound the influence of recording-specific spectral templates and S2 timing."""
    first = find_peaks(probabilities[:, 1], height=0.8, distance=20)[0]
    second = find_peaks(probabilities[:, 2], height=0.7, distance=20)[0]
    if min(len(first), len(second)) < 5:
        return np.zeros(len(times))
    frames = np.clip(np.rint(times * FRAME_RATE).astype(int), 0, len(features) - 1)

    def spectra(indices):
        nearby = np.clip(indices[:, None] + np.arange(-2, 3), 0, len(features) - 1)
        return features[nearby].mean(axis=1)

    s1 = np.median(spectra(first), axis=0)
    s2 = np.median(spectra(second), axis=0)
    # Project onto the S2-to-S1 axis. Shrink the score for indistinct templates.
    contrast = s1 - s2
    projection = (spectra(frames) - (s1 + s2) / 2) @ contrast
    acoustic = np.clip(2 * projection / (contrast @ contrast + 2), -1, 1)
    timing = _s2_support(frames, first, second, probabilities)
    return np.clip(acoustic + timing, -1, 1)


def s1_frame_peaks(probabilities, threshold):
    """Frame index of the P(S1) maximum in each run of frames at or above the threshold."""
    above = np.append(probabilities[:, 1] >= threshold, False).astype(np.int8)
    edges = np.diff(np.concatenate(([0], above)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return np.array([a + int(np.argmax(probabilities[a:b, 1])) for a, b in zip(starts, ends)], dtype=int)


def peak_features(times, probabilities):
    """Per candidate: S1 and S2 evidence near it, their contrast, and S1 evidence of its neighbours."""
    n = len(times)
    if probabilities is None:
        return np.full((n, 7), np.nan)
    frame = np.clip(np.round(np.asarray(times) * FRAME_RATE).astype(int), 0, len(probabilities) - 1)
    reach = 4  # +/- 40 ms
    offsets = np.arange(-reach, reach + 1)
    near = np.clip(frame[:, None] + offsets, 0, len(probabilities) - 1)
    s1 = probabilities[near, 1].max(axis=1)
    s2 = probabilities[near, 2].max(axis=1)
    eps = 1e-4
    contrast = np.log((s1 + eps) / (s2 + eps))
    index = np.arange(n)
    neighbours = [s1[np.clip(index + k, 0, n - 1)] for k in (-2, -1, 1, 2)]
    return np.column_stack([s1, s2, contrast, *neighbours])
