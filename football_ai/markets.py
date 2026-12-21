"""Turn goal expectations into a full set of market probabilities."""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from .models import dc_tau

MAX_GOALS = 10
FIRST_HALF_SHARE = 0.445  # share of goals scored before half-time (top-5 league average)


def score_matrix(lam: float, mu: float, rho: float = 0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    """P(home = i, away = j) with the Dixon-Coles low-score correction."""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    if rho:
        x, y = np.meshgrid(g, g, indexing="ij")
        m = m * dc_tau(x, y, lam, mu, rho)
    return m / m.sum()


def outcome_probs(m: np.ndarray) -> dict:
    return {"home": float(np.tril(m, -1).sum()), "draw": float(np.trace(m)), "away": float(np.triu(m, 1).sum())}


def _totals(m):
    g = np.arange(m.shape[0])
    tot = np.add.outer(g, g)
    return {t: float(m[tot <= t].sum()) for t in range(0, 2 * m.shape[0] - 1)}


def asian_handicap(m: np.ndarray, line: float) -> dict:
    """Home win/push/lose probabilities for a home handicap `line` (e.g. -1.5, -1, -0.5, 0, +0.5)."""
    g = np.arange(m.shape[0])
    diff = np.subtract.outer(g, g) + line
    return {"home": float(m[diff > 0].sum()), "push": float(m[diff == 0].sum()), "away": float(m[diff < 0].sum())}


PICK_MARGIN = 0.20   # backtested: the favourite's score unless the game is close to a coin-flip with the draw


def pick_score(m: np.ndarray, margin: float = PICK_MARGIN) -> tuple[str, float]:
    """The score to put your name on.

    The single most likely cell is 1-1 in about two thirds of matches (draws pile their
    probability into one cell while wins spread over 1-0, 2-0, 2-1...). So: take the most
    likely result, and show its most likely score; fall back to the overall mode only when the
    favourite is within `margin` of the draw. Backtested on 2,245 matches this hits as often
    as always picking the mode (and more often in Europe) while only calling draws in ~36%.
    """
    p = outcome_probs(m)
    o = max(p, key=p.get)
    i, j = np.indices(m.shape)
    if o != "draw" and p[o] - p["draw"] <= margin:
        mask = np.ones_like(m, dtype=bool)
    else:
        mask = {"home": i > j, "draw": i == j, "away": i < j}[o]
    a, b = np.unravel_index(np.where(mask, m, -1).argmax(), m.shape)
    return f"{a}-{b}", float(m[a, b])


def top_scores(m: np.ndarray, n: int = 10) -> list[tuple[str, float]]:
    flat = [(f"{i}-{j}", float(m[i, j])) for i in range(m.shape[0]) for j in range(m.shape[1])]
    return sorted(flat, key=lambda kv: -kv[1])[:n]


def first_goal(lam: float, mu: float, p_none: float | None = None) -> dict:
    """Team to score first, from competing Poisson processes (same time profile for both).

    p_none (P of 0-0) can be passed in from the corrected score matrix so markets stay consistent.
    """
    tot = lam + mu
    p_none = float(np.exp(-tot)) if p_none is None else float(p_none)
    return {"home": (1 - p_none) * lam / tot, "away": (1 - p_none) * mu / tot, "none": p_none}


def matrix_markets(m: np.ndarray) -> dict:
    """Every market that can be read straight off a final-score probability matrix."""
    res = outcome_probs(m)
    cum = _totals(m)
    hs = m.sum(axis=1); as_ = m.sum(axis=0)
    g = np.arange(m.shape[0])
    p_btts = float(1 - hs[0] - as_[0] + m[0, 0])
    diff = np.subtract.outer(g, g)
    tot = np.add.outer(g, g)
    return {
        "result": res,
        "pick_score": pick_score(m),
        "double_chance": {"1X": res["home"] + res["draw"], "12": res["home"] + res["away"],
                          "X2": res["draw"] + res["away"]},
        "draw_no_bet": {"home": res["home"] / max(res["home"] + res["away"], 1e-12),
                        "away": res["away"] / max(res["home"] + res["away"], 1e-12)},
        "exact_scores": top_scores(m, 12),
        "over_under": {f"{t + 0.5}": {"over": 1 - cum[t], "under": cum[t]} for t in range(0, 6)},
        "btts": {"yes": p_btts, "no": 1 - p_btts},
        "team_goals": {
            "home": {f"over {t + 0.5}": float(hs[t + 1:].sum()) for t in range(0, 4)},
            "away": {f"over {t + 0.5}": float(as_[t + 1:].sum()) for t in range(0, 4)},
        },
        "clean_sheet": {"home": float(as_[0]), "away": float(hs[0])},
        "win_to_nil": {"home": float(m[1:, 0].sum()), "away": float(m[0, 1:].sum())},
        "winning_margin": {d: float(m[diff == d].sum()) for d in range(-4, 5)},
        "asian_handicap": {f"{l:+g}": asian_handicap(m, l) for l in (-2.5, -1.5, -1.0, -0.5, 0.0, 0.5, 1.5)},
        "odd_even": {"odd": float(m[tot % 2 == 1].sum()), "even": float(m[tot % 2 == 0].sum())},
    }


def all_markets(lam: float, mu: float, rho: float = 0.0) -> dict:
    m = score_matrix(lam, mu, rho)

    ht = score_matrix(lam * FIRST_HALF_SHARE, mu * FIRST_HALF_SHARE, rho * 0.5)
    sh = score_matrix(lam * (1 - FIRST_HALF_SHARE), mu * (1 - FIRST_HALF_SHARE))
    ht_res = outcome_probs(ht)

    # HT/FT: final result = HT goal difference + 2nd-half goal difference (halves independent).
    n = sh.shape[0]
    d2 = {}
    for k in range(n):
        for l in range(n):
            d2[k - l] = d2.get(k - l, 0.0) + sh[k, l]
    diffs = np.array(sorted(d2)); pd2 = np.array([d2[d] for d in diffs]); pd2 /= pd2.sum()
    htft = {f"{a}/{b}": 0.0 for a in ("home", "draw", "away") for b in ("home", "draw", "away")}
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            a = "home" if i > j else "draw" if i == j else "away"
            final = (i - j) + diffs
            htft[f"{a}/home"] += ht[i, j] * float(pd2[final > 0].sum())
            htft[f"{a}/draw"] += ht[i, j] * float(pd2[final == 0].sum())
            htft[f"{a}/away"] += ht[i, j] * float(pd2[final < 0].sum())

    out = matrix_markets(m)
    out.update({
        "expected_goals": {"home": lam, "away": mu, "total": lam + mu},
        "first_goal": first_goal(lam, mu, m[0, 0]),
        "half_time": ht_res,
        "ht_ft": htft,
        "highest_scoring_half": _highest_half(lam, mu),
        "matrix": m,
    })
    return out


def _highest_half(lam, mu):
    t = lam + mu
    g = np.arange(MAX_GOALS + 1)
    p1 = poisson.pmf(g, t * FIRST_HALF_SHARE)
    p2 = poisson.pmf(g, t * (1 - FIRST_HALF_SHARE))
    joint = np.outer(p1, p2)
    return {"first": float(np.tril(joint, -1).sum()), "second": float(np.triu(joint, 1).sum()),
            "tie": float(np.trace(joint))}


def fair_odds(p: float) -> float:
    return float("inf") if p <= 0 else 1.0 / p


def outcome_probs_vec(lam, mu, rho=0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Vectorised 1X2 for many matches at once -> array (n, 3) of home/draw/away."""
    lam = np.asarray(lam, float); mu = np.asarray(mu, float)
    rho = np.broadcast_to(np.asarray(rho, float), lam.shape)
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], lam[:, None]); pa = poisson.pmf(g[None, :], mu[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= np.clip(1 - lam * mu * rho, 1e-6, None)
    m[:, 0, 1] *= np.clip(1 + lam * rho, 1e-6, None)
    m[:, 1, 0] *= np.clip(1 + mu * rho, 1e-6, None)
    m[:, 1, 1] *= np.clip(1 - rho, 1e-6, None)
    m /= m.sum(axis=(1, 2), keepdims=True)
    tri = np.subtract.outer(g, g)
    return np.stack([m[:, tri > 0].sum(1), m[:, tri == 0].sum(1), m[:, tri < 0].sum(1)], axis=1)


def rates_from_odds(odds: dict) -> tuple[float, float]:
    """Back out the expected goals (home, away) implied by bookmaker 1X2 (+ total) probabilities."""
    from scipy.optimize import minimize
    target = np.array([odds["home"], odds["draw"], odds["away"]])
    line, p_over = odds.get("total"), odds.get("over")

    def loss(z):
        l, m = np.exp(z)
        mat = score_matrix(l, m)
        o = outcome_probs(mat)
        err = np.sum((np.array([o["home"], o["draw"], o["away"]]) - target) ** 2)
        if line and p_over is not None:
            g = np.arange(mat.shape[0]); tot = np.add.outer(g, g)
            err += (float(mat[tot > line].sum()) - p_over) ** 2
        return err
    res = minimize(loss, np.log([1.45, 1.15]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8})
    l, m = np.exp(res.x)
    return float(l), float(m)


def market_score(odds: dict | None, rho: float = 0.0) -> str | None:
    """The exact score a bookmaker's prices point to (same pick rule), kept only to compare with the brain's own."""
    if not odds or not all(odds.get(k) for k in ("home", "draw", "away")):
        return None
    try:
        return pick_score(score_matrix(*rates_from_odds(odds), rho))[0]
    except Exception:
        return None


# --- The banker: the one safe thing to say about every game -------------------------------------
# A 1X2 pick tops out near 50-55% for every model in the world, so "80% sure" is only honest on
# a *safer market*. Every game gets the most informative market the model rates at >= BANKER_MIN
# (lowest probability that still clears the bar), so the pick says as much as it safely can.
# Walk-forward backtest, 3,437 domestic matches: rated >= 80% -> came in 85.7% of the time.
BANKER_MIN = 0.80
BANKERS = {   # key: (label template, hit test on (home goals, away goals))
    "home_win": ("{home} to win", lambda h, a: h > a),
    "away_win": ("{away} to win", lambda h, a: h < a),
    "1x": ("{home} or draw", lambda h, a: h >= a),
    "x2": ("{away} or draw", lambda h, a: h <= a),
    "o15": ("Over 1.5 goals", lambda h, a: h + a >= 2),
    "u35": ("Under 3.5 goals", lambda h, a: h + a <= 3),
    "u45": ("Under 4.5 goals", lambda h, a: h + a <= 4),
    "home_scores": ("{home} to score", lambda h, a: h >= 1),
    "away_scores": ("{away} to score", lambda h, a: a >= 1),
    # slip-only legs: too obvious to be a game's banker, but ~95% safe, which is what an 80% slip needs
    "o25": ("Over 2.5 goals", lambda h, a: h + a >= 3),
    "u25": ("Under 2.5 goals", lambda h, a: h + a <= 2),
    "btts": ("Both teams to score", lambda h, a: h >= 1 and a >= 1),
    "nobtts": ("Not both teams to score", lambda h, a: h == 0 or a == 0),
    "o05": ("Over 0.5 goals", lambda h, a: h + a >= 1),
    "u55": ("Under 5.5 goals", lambda h, a: h + a <= 5),
}
SAFE_KEYS = ("home_win", "away_win", "1x", "x2", "o15", "u35", "u45", "home_scores", "away_scores", "o05", "u55")
PLAY_KEYS = ("home_win", "away_win", "o25", "u25", "btts", "nobtts")   # the headline plays for the mixed slip
BANKER_KEYS = ("home_win", "away_win", "1x", "x2", "o15", "u35", "u45", "home_scores", "away_scores")


def banker_probs(m: np.ndarray) -> dict:
    H, A = np.indices(m.shape)
    T = H + A
    return {"home_win": float(m[H > A].sum()), "away_win": float(m[H < A].sum()),
            "1x": float(m[H >= A].sum()), "x2": float(m[H <= A].sum()),
            "o15": float(m[T >= 2].sum()), "u35": float(m[T <= 3].sum()), "u45": float(m[T <= 4].sum()),
            "home_scores": float(m[H >= 1].sum()), "away_scores": float(m[A >= 1].sum()),
            "o05": float(m[T >= 1].sum()), "u55": float(m[T <= 5].sum()),
            "o25": float(m[T >= 3].sum()), "u25": float(m[T <= 2].sum()),
            "btts": float(m[(H >= 1) & (A >= 1)].sum()), "nobtts": float(1 - m[(H >= 1) & (A >= 1)].sum())}


def banker(m: np.ndarray, minimum: float = BANKER_MIN) -> dict:
    """The most informative market rated >= `minimum`; if none clears it, the safest one (meets=False)."""
    pr = {k: p for k, p in banker_probs(m).items() if k in BANKER_KEYS}
    ok = {k: p for k, p in pr.items() if p >= minimum}
    key = min(ok, key=ok.get) if ok else max(pr, key=pr.get)
    return {"key": key, "p": pr[key], "meets": bool(ok)}


def banker_label(key: str, home: str, away: str) -> str:
    return BANKERS[key][0].format(home=home, away=away)


def banker_hit(key: str, hg: int, ag: int) -> bool:
    return bool(BANKERS[key][1](hg, ag))


def call_prob(m: np.ndarray, key: str) -> float:
    """Chance a market lands under a final-score matrix (pre-match or in-play)."""
    n = m.shape[0]
    return float(sum(m[h, a] for h in range(n) for a in range(m.shape[1]) if banker_hit(key, h, a)))


ODDS_KEYS = tuple(k for k in BANKERS if k not in ("o05", "u55"))   # legs worth adding to a 5.5+ slip


def slip_candidates(m: np.ndarray, home: str, away: str, pairs: bool = False) -> list[dict]:
    """Every leg one game can give a slip: single markets, its likeliest exact scores and, for short days,
    same-game pairs priced exactly from the score grid (so "Win + Over 1.5" is not double counted)."""
    pr = banker_probs(m)
    out = [{"key": k, "label": banker_label(k, home, away), "p": float(pr[k])} for k in ODDS_KEYS if k in pr]
    out += [{"key": f"exact:{sc}", "label": f"Exact score {sc}", "p": float(p)} for sc, p in top_scores(m, 3)]
    if pairs:
        n = m.shape[0]
        for i, a in enumerate(ODDS_KEYS):
            for b in ODDS_KEYS[i + 1:]:
                p = float(sum(m[h, g] for h in range(n) for g in range(n) if banker_hit(a, h, g) and banker_hit(b, h, g)))
                if 0.02 < p < min(pr[a], pr[b]) - 0.02:       # a real combination, not one market implying the other
                    out.append({"key": f"pair:{a}+{b}", "label": f"{banker_label(a, home, away)} + {banker_label(b, home, away)}", "p": p})
    return out


def leg_hit(key: str, hg: int, ag: int) -> bool:
    if key.startswith("exact:"):
        return key[6:] == f"{hg}-{ag}"
    if key.startswith("pair:"):
        return all(banker_hit(k, hg, ag) for k in key[5:].split("+"))
    return banker_hit(key, hg, ag)


def safest(m: np.ndarray) -> dict:
    """The single safest market in the game (used for the 80% slip)."""
    pr = {k: p for k, p in banker_probs(m).items() if k in SAFE_KEYS}
    k = max(pr, key=pr.get)
    return {"key": k, "p": pr[k]}


def best_play(m: np.ndarray) -> dict:
    """The headline play (win, over/under 2.5, both teams to score) the model likes most in this game."""
    pr = {k: p for k, p in banker_probs(m).items() if k in PLAY_KEYS}
    k = max(pr, key=pr.get)
    return {"key": k, "p": pr[k]}
