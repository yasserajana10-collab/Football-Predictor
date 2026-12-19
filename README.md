# ⚽ Football-Predictor: Match Brain, a learning football prediction agent (for education)

Pre-match **and live** probabilities for (nearly) every football market, from a statistical brain
that logs its own forecasts, grades them when results land, and adapts.

> Educational tool. Football is noisy: even a perfectly calibrated 60% pick loses 4 times in 10.
> Out of sample this model is solid, but bookmaker closing odds are still a bit sharper. Don't bet the bike on it. 🏍️

## Quick start
```bash
pip install -e .            # or: pip install numpy pandas scipy
python -m football_ai learn # download data, grade old predictions, refit, predict upcoming
python -m football_ai predict arsenal "man city"
python -m football_ai report arsenal "man city" --html dashboards/match.html
```

## 🔴 Live board (Premier League · Bundesliga · La Liga · Champions League)
```bash
python -m football_ai sync      # latest results: top 5 + UCL/UEL/UECL + 5 extra leagues, then learn
python -m football_ai serve     # http://localhost:8000: auto-refreshing, keeps learning while it runs
python -m football_ai board     # one-off static snapshot -> dashboards/board/index.html
```
The board shows **live matches** (in-play win/draw/win, next goal, goal in next 10', most likely final
scores, shots / on target / corners / possession, goal & card timeline), **upcoming fixtures** for the next
7 days (1X2, xG, likely score, over 2.5, BTTS), **recent results** with a ✓/✗ against what the brain
said before kick-off, and the **track record** with a calibration chart. Click any match for its full
dashboard. While `serve` runs it polls every 60 s, stores finished results, learns incident rates
(cards, penalties, corners) from them, grades its predictions and refits. Use `--only en.1,de.1,es.1,it.1,fr.1`
to add Serie A and Ligue 1.

Live data: ESPN's public scoreboard (`site.api.espn.com`, no key needed; unofficial, may change).

### Why not 99.99%?
Nobody can do that in football, and anyone claiming it is selling something. One deflection, penalty or keeper
error decides about a quarter of all matches. The best models and the betting markets get the 1X2 right
about 50–55% of the time and the exact score 12–15%. What a good model *can* be is **calibrated**: when it
says 70%, it happens 7 times in 10. The board's calibration chart checks exactly that on 1,700+ matches.

## Commands
| command | what it does |
|---|---|
| `learn` | the learning cycle: refresh results → grade logged predictions → adapt → refit → log new predictions |
| `predict HOME AWAY [--neutral] [--json] [--html f]` | full pre-match market set |
| `live HOME AWAY --minute 67 --score 1-1 --reds 0-1 --xg 1.2-0.8` | in-play probabilities from the current state (`--shots`, `--sot`, `--added` also work) |
| `live HOME AWAY -i` | interactive live mode: type `g h 23` (home goal, 23'), `r a 40` (away red), `m 70`, `xg 1.1 0.4`, `html` |
| `simulate HOME AWAY [--seed 7]` | random match played minute by minute, with the brain updating live |
| `replay --start 2025-08-15 --weeks 20` | **watch it learn**: relive past weeks blind, grade, adapt, repeat |
| `backtest` | walk-forward test on last season vs a baseline |
| `tune [--quick]` | self-tuning: grid search of its own hyperparameters by out-of-sample score |
| `status` | trust weights, calibration, track record, learning journal |
| `fixtures` | the pending predictions it has logged |
| `add-result HOME AWAY 2-1` | teach a result the open feed doesn't have yet |
| `log-events --penalty 1 --var-overturn 2 --yellow-cards 5 --corners 11 --red-card 0` | teach real incident counts |
| `table en.1` / `teams` | power ratings / team names |
| `sync [--since 2026-10-01]` | backfill results from the live feed (fills the open-data lag) and learn |
| `board` / `serve [--port 8000]` | live board: static snapshot / auto-refreshing server |

Leagues: `--leagues en.1,es.1,de.1,it.1,fr.1` (Premier League, La Liga, Bundesliga, Serie A, Ligue 1).

## Markets
Result (1X2), double chance, draw-no-bet, **exact score grid**, over/under 0.5–5.5, BTTS, team goals,
clean sheet, win to nil, **first team to score**, half-time result, **HT/FT**, highest-scoring half,
winning margin, Asian handicap, odd/even, **anytime / first / 2+ goalscorer**, **VAR overturn,
VAR-disallowed goal, penalty via VAR, red card via VAR**, any penalty (and per team), red card, yellows,
corners. Live mode adds **next goal**, goal in next 10/15 min and rest-of-match versions of all of it.

## How the brain works
**Pre-match experts**
* **Dixon-Coles**: attack/defence strength per team + home advantage, time-decayed (recent games weigh
  more), low-score correction (rho), ridge shrinkage; promoted teams start weaker.
* **Elo**: goal-difference-aware ratings, mapped to expected goals with a fitted log-linear link.
* **Global Dixon-Coles** (brain v2): one model over the top 5, Portugal, Netherlands, Belgium, Scotland,
  Turkey *and* every Champions / Europa / Conference League game since 2023. League strength + team
  strength, so cup nights teach it how strong each league is (Premier League ≈ +0.70, Scottish ≈ −0.81
  in log-goals). This is what prices Benfica v Bayern or Celtic v Real Madrid.
* **Global Elo**: one rating pool across all of it, start ratings by league tier.
* **Betting market**: when the feed has odds, the implied expected goals become a fifth expert.
* Blended in log-goal space. Trust is **learned online** (Hedge / multiplicative weights), separately for
  league games and European nights: whichever expert has been predicting better lately gets more trust.
  Starting trust comes from the walk-forward backtest (`backtest --seed N`), regularised toward equal
  weights because unregularised "optimal" weights lost out of sample.

**Live engine**: exact minute-by-minute Markov chain over the scoreline:
goal rate rises through the match (~55% of goals after half-time), stoppage time,
**game state** (trailing side pushes, leader sits back), **red cards** (−28% own / +22% opponent per card),
and a Bayesian **live-form** update from xG (or shots / shots on target).

**Incidents (VAR, penalties, cards, corners)**: league-prior rates (Gamma-Poisson), scaled by expected
goals (box action) and match closeness, and **learned** from counts you log with `log-events`.
The open data has no incident data, so treat these as priors until you feed it real counts.

**Learning loop** (`learn`, also visible in `replay`):
1. predictions are logged *before* matches (no hindsight possible)
2. when results arrive they're graded: accuracy, RPS, log loss, Brier, exact-score hits, O2.5 Brier
3. Hedge shifts trust between experts; draw calibration nudges rho if it over/under-calls draws
4. both experts are refit on all data; `tune` re-picks hyperparameters by walk-forward backtest

## Measured performance (walk-forward, 2025-26, matches never seen in training)
Domestic, top 5 leagues, 1,728 matches:

| model | accuracy | RPS ↓ | log loss ↓ |
|---|---|---|---|
| baseline (league frequencies) | 43.9% | 0.2294 | 1.074 |
| Dixon-Coles (league) | 51.6% | 0.2033 | 0.997 |
| Elo (league) | 51.0% | 0.2034 | 0.997 |
| Dixon-Coles (global) | 51.3% | 0.2028 | 0.995 |
| Elo (global) | 51.6% | 0.2029 | 0.996 |
| blend v1 (league experts) | 51.1% | 0.2030 | 0.996 |
| **blend v2 (shipped)** | **51.3%** | **0.2025** | **0.994** |

European cups (UCL / UEL / UECL), 517 matches:

| model | accuracy | RPS ↓ | log loss ↓ |
|---|---|---|---|
| baseline | 48.9% | 0.2356 | 1.029 |
| Dixon-Coles (global) | 56.5% | 0.2105 | 0.963 |
| Elo (global) | 55.9% | 0.2169 | 0.987 |
| **blend v2 (shipped)** | **55.9%** | **0.2104** | **0.964** |

Blend weights are cross-fitted on time halves (fit on one, scored on the other), so these are honest.
The board also tracks **brain vs bookmakers** on the same graded matches: the market is the bar to beat.

Most-likely exact score hits ~12–13% of the time, which is about the ceiling for exact scores.

## Data
Results come from [openfootball/football.json](https://github.com/openfootball/football.json) (free, open),
cached in `data/raw/`. It is community-maintained and can lag real time. Use `add-result` to fill gaps.
No scorer data is included: copy `data/squads.example.json` → `data/squads.json` with real player xG/90
or goal shares to get named scorer markets (otherwise you get clearly labelled position estimates).

## Files
`football_ai/` → `data.py` (feed) · `models.py` (Dixon-Coles, Elo) · `markets.py` · `live.py` (in-play chain) ·
`events.py` (VAR/cards/corners) · `players.py` (scorers) · `brain.py` (agent, learning, backtest, tuning) ·
`report.py` (match dashboard) · `feeds.py` (live feed + odds) · `world.py` (cups + extra leagues, team ids) · `board.py` (live board) · `serve.py` (server) · `cli.py`. Agent memory: `data/brain.json`. Tests: `pytest`.
