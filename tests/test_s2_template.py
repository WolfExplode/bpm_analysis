import numpy as np

from pcg.engine.sound_classifier import refine_s2_by_template

SR = 600


def _bump(n, centre, width):
    t = np.arange(n) - centre
    return np.exp(-0.5 * (t / width) ** 2)


def _recording(n_beats=10, rr=0.8, s2_delay=0.3):
    n = round((n_beats + 1) * rr * SR)
    env = np.zeros(n)
    s1 = [round((0.2 + i * rr) * SR) for i in range(n_beats)]
    s2 = [p + round(s2_delay * SR) for p in s1]
    for p in s1:
        env += 1.0 * _bump(n, p, 12)
    for p in s2:
        env += 0.6 * _bump(n, p, 5)  # S2s are narrow
    return env, np.array(s1), np.array(s2)


def test_template_replaces_a_wrong_s2_with_the_template_like_candidate():
    env, s1, s2 = _recording()
    decoy = s1[4] + round(0.08 * SR)
    env += 0.9 * _bump(len(env), decoy, 18)  # louder but broad, unlike other S2s
    pairs = [(int(a), int(b)) for a, b in zip(s1, s2)]
    pairs[4] = (int(s1[4]), int(decoy))
    candidates = np.sort(np.r_[s1, s2, decoy])
    out = dict(refine_s2_by_template(s1, pairs, candidates, env, SR))
    assert out[int(s1[4])] == int(s2[4])
    assert all(out[int(a)] == int(b) for a, b in zip(s1, s2))


def test_template_leaves_pairs_alone_without_enough_examples():
    env, s1, s2 = _recording(n_beats=4)
    pairs = [(int(a), int(b)) for a, b in zip(s1, s2)]
    assert refine_s2_by_template(s1, pairs, np.sort(np.r_[s1, s2]), env, SR) == pairs


def test_fill_adds_s2_only_when_requested():
    env, s1, s2 = _recording()
    pairs = [(int(a), int(b)) for a, b in zip(s1, s2) if a != s1[3]]
    candidates = np.sort(np.r_[s1, s2])
    kept = dict(refine_s2_by_template(s1, pairs, candidates, env, SR))
    filled = dict(refine_s2_by_template(s1, pairs, candidates, env, SR, fill=True))
    assert int(s1[3]) not in kept
    assert filled[int(s1[3])] == int(s2[3])
