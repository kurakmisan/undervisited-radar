#!/usr/bin/env python3
"""Undervisited Radar — make.fun entry for @ambrela.

Ranks the eligible games (<25,000 total visits) in one snapshot most
likely to pass 100,000 total visits within the next 30 days.

Method: a logistic-regression breakout model (21 features: per-game
growth/level/staying-power signals plus snapshot-level platform signals),
fitted on the 12 public practice snapshots shipped in the kit
(leave-one-snapshot-out score 0.507 mean, 64/96 dev points at the 0.4
practice bar). Picks are chosen by maximising the expected DCG score
under the model probabilities; the list is empty when the best
candidate's probability is below 0.20 (the correct answer on a week
where nothing broke out).

Runtime contract (program/v1): reads the snapshot from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out. Also accepts explicit
input/output paths as argv, and stdin/stdout as a fallback. Pure
standard library, deterministic (no randomness, no network, no time
dependence), well inside the 2-second cap.
"""

import json
import math
import os
import sys

# Fitted on the 12 public practice snapshots (logistic regression, L2=2).
# Feature order matches features() below.
WEIGHTS = [
    0.782734, 0.494924, -0.137558, 0.002724, 0.253104, 0.246561,
    0.118349, 0.411512, 0.255333, -0.125848, -0.676877, 0.944921,
    0.051792, 0.375485, 0.3055, -0.180387, 0.14448, 0.303114,
    0.503121, -0.169682, 0.282967,
]
BIAS = -5.440969
MU = [
    4.712229, 4.624823, 0.123526, 0.036986, 0.154443, 0.616578,
    8.060291, 0.052467, 0.694935, 3.572775, 1.144359, 0.409529,
    0.852258, 0.920464, 0.547756, 2.46681, 0.071776, 0.030304,
    0.376344, 0.739341, 0.225159,
]
SD = [
    1.546112, 1.50224, 0.204319, 0.119707, 0.275904, 1.723823,
    1.31499, 0.029847, 0.387407, 1.581743, 0.659791, 0.173186,
    0.287697, 0.863332, 0.369869, 0.510765, 0.14264, 0.029339,
    0.0752, 1.279066, 0.719668,
]

GATE = 0.20  # empty list when the best candidate is below this probability
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]  # DCG rank weights


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _ols_slope(dv):
    n = len(dv)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in dv]
    mx = (n - 1) / 2.0
    my = _mean(ys)
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den


def _theil_sen(dv):
    ys = [math.log(v + 1) for v in dv]
    slopes = []
    n = len(ys)
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return _median(slopes)


def _week_features(games):
    """Snapshot-level signals: platform drift, median growth, share growing."""
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    # Platform drift needs full 14-day series on established games;
    # short example snapshots (7 days) carry no drift signal -> 0.
    est = [g for g in games
           if (g.get("visits") or 0) >= 25000 and len(g.get("daily_visits") or []) >= 14]
    if est:
        d1 = sum(sum(g["daily_visits"][:7]) for g in est)
        d2 = sum(sum(g["daily_visits"][7:]) for g in est)
        drift = math.log((d2 + 1.0) / (d1 + 1.0))
    else:
        drift = 0.0
    slopes = [_ols_slope(g.get("daily_visits") or []) for g in elig]
    med_slope = _median(slopes)
    frac_grow = (sum(1 for s in slopes if s > 0.1) / len(slopes)) if slopes else 0.0
    return drift, med_slope, frac_grow


def _features(game, wf):
    dv = list(game.get("daily_visits") or [])
    n = len(dv)
    if n == 0:
        # No history at all: no signal. Return neutral features; the
        # caller skips such games, but never crash on them.
        return [0.0] * 21
    level3 = _mean(dv[-3:]) if n >= 3 else _mean(dv)
    level7 = _mean(dv[-7:]) if n >= 7 else _mean(dv)
    slope = _ols_slope(dv)
    ts = _theil_sen(dv)
    half = max(1, n // 2)
    rg = math.log((_mean(dv[-half:]) + 1.0) / (_mean(dv[:half]) + 1.0)) / max(1, n - half)
    last_ratio = dv[-1] / max(_mean(dv[-7:-1]) if n >= 2 else 1.0, 1.0)
    med = _median(dv)
    spike = (max(dv) / med) if med > 0 else 1.0
    mono = sum(1 for a, b in zip(dv, dv[1:]) if b > a) / max(1, n - 1)
    nz = sum(1 for v in dv if v > 0)
    visits = game.get("visits") or 0
    mom = math.log((_mean(dv[-3:]) + 1.0) / (_mean(dv[-7:-3]) + 1.0)) if n >= 7 else 0.0
    recent_share = sum(dv) / max(visits, 1)
    first_nz = next((i for i, v in enumerate(dv) if v > 0), n)
    eff_age = n - first_nz
    return [
        math.log1p(level3),
        math.log1p(level7),
        slope,
        ts,
        rg,
        mom,
        math.log1p(visits),
        (game.get("favorites") or 0) / max(visits, 1),
        (game.get("avg_session_min") or 0.0) / 20.0,
        math.log(max(game.get("days_since_release") or 1, 1)),
        math.log1p(spike),
        mono,
        nz / 14.0,
        math.log1p(last_ratio),
        recent_share,
        math.log1p(eff_age),
        wf[0], wf[1], wf[2],
        slope * math.log1p(level3),
        ts * math.log1p(level3),
    ]


def _probability(game, wf):
    x = _features(game, wf)
    z = sum(w * (xi - m) / s for w, xi, m, s in zip(WEIGHTS, x, MU, SD)) + BIAS
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _choose_list(probs):
    """probs: [(p, id)] sorted by p desc. Maximise expected DCG score."""
    ps = [p for p, _ in probs]
    t_hat = sum(ps)
    p_nothing = math.exp(-t_hat) if t_hat < 700 else 0.0
    best_k, best_ev = 0, p_nothing
    for k in range(1, min(10, len(ps)) + 1):
        num = sum(ps[i] * W[i] for i in range(k))
        dn = max(k, min(int(round(t_hat)), 10)) if t_hat >= 1 else k
        den = sum(W[:dn])
        ev = num / den
        if ev > best_ev:
            best_ev, best_k = ev, k
    return [gid for _, gid in probs[:best_k]]


def rank(snapshot):
    games = snapshot.get("games", [])
    wf = _week_features(games)
    probs = []
    seen_ids = set()
    for game in games:
        if (game.get("visits") or 0) >= 25000:
            continue
        gid = game.get("id")
        if not gid or gid in seen_ids:
            continue  # missing id or duplicate id: never emit twice
        if not game.get("daily_visits"):
            continue  # no history: no signal, skip rather than guess
        seen_ids.add(gid)
        probs.append((_probability(game, wf), gid))
    probs.sort(key=lambda t: (-t[0], t[1]))
    if not probs or probs[0][0] < GATE:
        return []
    return _choose_list(probs)


def _process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    answer = {"ranked": rank(snapshot)}
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(answer) + "\n")


def main(argv):
    if len(argv) >= 3:
        _process(argv[1], argv[2])
        return
    # Grader contract: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR stand in
    # for /input and /output outside a container (process driver sets
    # them from the mounts; in a container they are the mounts).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            for name in names:
                case = name[:-3]
                _process(os.path.join(in_dir, name),
                         os.path.join(out_dir, case + ".out"))
            return
    # Fallback: stdin -> stdout (local development).
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank(snapshot)}) + "\n")


if __name__ == "__main__":
    main(sys.argv)
