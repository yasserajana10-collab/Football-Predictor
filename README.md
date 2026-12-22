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

## 🔴 Live board (Premier League · Bundesliga · La Liga · Serie A · Champions League · Botola Pro)
```bash
python -m football_ai sync      # latest results: top 5 + UCL/UEL/UECL + 5 extra leagues + Botola Pro, then learn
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
Botola Pro isn't on ESPN: it comes from TheSportsDB's free API (`www.thesportsdb.com`, league 4520). The free
tier has results, fixtures and live scores but no shot or card data, so Moroccan teams are rated by results.

**Predicted score.** The single most likely scoreline is 1-1 in about two thirds of matches (draws pile their
probability into one cell; wins spread over 1-0, 2-0, 2-1...). So the board shows the *predicted* score: the
favourite's most likely score, or a draw only when the game is close to a coin-flip. Backtested, this hits the
exact score more often than always showing the single most likely cell (13.0% vs 12.5% in league games).

**💬 Match agent.** Every match page has an "Ask the brain" chat (live cards open it directly). It follows that
game's live feed every 30 s (score, minute, shots, cards, scorers) and answers questions by re-running the in-play
engine: *who wins? next goal? goal in the next 15 min? over 2.5? both teams to score? will it end 2-1? can Como come
back? Milan clean sheet? red card / penalty chance?* and *what if Milan score now? what if Como get a red card?*
It also reads the live **lineups** (ESPN match summary): who's on the pitch, who came off the bench, in-game shots,
goals, assists and cards, so it answers player questions: *will Pedri assist in the last 10 minutes? will Fermín score?
will Jon Martín get a second yellow?* (team goal rate in that window × the player's usual share of his team's goals,
by role, lifted by his shots today). Questions it can't handle point to the Claude analyst.
It runs in the browser: no server, no API key.

**🧠 Claude analyst** (`analyst/`). The board's agent answers instantly from the maths. For real reasoning there's a
page on claude.ai where Claude searches the live score, lineups and team news, re-runs the brain on that state, and then
thinks it through: its own percentages, predicted score, what the model can't see, where it disagrees and why.
Build it with `python analyst/build.py OUT_DIR`; it needs claude.ai to run, so it isn't part of the GitHub Pages site.

**Team stats** (`teams.html`): every league's table plus how teams are really playing: form, trend,
the brain's power rating, goals and shot-based xG for/against, shots on target, a "luck" index (goals
vs chances at both ends, which tends to even out), home/away points, clean sheets, BTTS, over 2.5.
Every match page also gets a "Season so far" comparison of the two teams.

### Why not 99.99%?
Nobody can do that in football, and anyone claiming it is selling something. One deflection, penalty or keeper
error decides about a quarter of all matches. The best models and the betting markets get the 1X2 right
about 50–55% of the time and the exact score 12–15%. What a good model *can* be is **calibrated**: when it
says 70%, it happens 7 times in 10. The board's calibration chart checks exactly that on 1,700+ matches.

## 🎯 The Call and daily bet slips

A winner pick is only ~52% reliable (every model, and the bookmakers, sit at 50–55%), so "at least 80% sure" is only honest on a **safer market**. Every game gets exactly one **🎯 The Call**: the most informative market the brain rates at 80% or more (a win, double chance, over 1.5, under 3.5 / 4.5, or a team to score). If nothing clears 80% it says so instead of faking it. The bar rises to 85% by itself if the live bankers (30+ graded) ever hit under 80%.

- **Backtest** (walk-forward, 3,437 domestic matches): bankers rated 80%+ came in **85.7%**, every game covered.
- **Three daily slips, pick one on the board** (every leg and slip shows its fair odds, 1 ÷ probability, no bookmaker margin):
  - 🛡️ **Safe · 5.5+ odds** (default): always pays **5.5 or more** (fair odds) and is the likeliest way to get there: one leg per game, as many games as possible (up to 6) so each leg is as safe as it can be; a short day uses a same-game combo priced exactly from the score grid (e.g. "Wydad to win + Over 1.5 goals"). Honest maths: 5.5 odds means it lands about 1 time in 5.5. Backtest with the shipped builder, every one of 362 match days 2024-26: fair odds 5.50-8.8 (avg 5.55), said 18.0%, **landed 18.5%**; 2026-27 so far 24% (74 days). Each day's slip is logged as it stood at its first kick-off and graded live.
  - 🧱 **Bankers · 80%+**: the whole slip is rated 80%+ to land. Safest leg per game (~95%: Under 5.5 goals, Over 0.5, double chance), legs added only while the combined chance stays 80%+, up to 5. Backtest, 362 days: **90%** landed. Tiny odds.
  - 🎲 **Mixed plays**: each game's favourite headline play (win, over/under 2.5, both teams to score), top 5. Backtest: predicted 13%, landed 12.5%.
  - 🔥 **Risky**: bold thinking. The brain's against-the-table calls first (max 2), the surest winners, and one exact score as the last leg. Exact-score picks hit 12% in backtest, so the whole slip is a long shot.
- **Exact scores are the brain's own study, never the market's.** The score grid comes from the five experts (Dixon-Coles and Elo, per league and Europe-wide, plus a shots-based rating); bookmaker prices are not in the blend (`MARKET_IN_BLEND = False`). Studied on 3,437 unseen matches: the grid is calibrated cell by cell, re-fitting it or fattening its tails gave no gain, and the pick rule (favourite's most likely score, draw only in near coin-flips) hits **12.3%**, level with always picking the single likeliest cell, but with coherent winners. Where ESPN carries odds, the board shows the score the bookmaker prices would imply next to the brain's, and the track record counts who hit more.
- **What the study of 19 Dec showed**: the brain is calibrated (predicted 43/24/32 vs actual 44/26/31 home/draw/away over 3,437 matches), so a 9/17 day is variance, not a bug. Boosting draws or goals gave no gain, so nothing was force-fitted to one weekend.
- **One call on every game, in every state.** Upcoming: the call with its fair odds. Live: the pre-match call and its chance *now* from the in-play model (✓ landed / ✗ gone as soon as the score decides it); a game nobody logged before kick-off gets an in-play call. Finished: graded ✓ / ✗. Games logged before the call existed get it rebuilt from the xG they logged pre-match (no hindsight), so the record starts with ~95 graded calls: **87% landed**.
- **Logging fix**: the brain used to freeze its *first* snapshot of a game (often a day early), so the newer fields (call, slips, players) never got logged or graded. It now keeps refreshing the snapshot until kick-off and grades the final pre-match view.
- Live track record (calls and slips) is on the board and graded with every result. `record.json` on the site has every graded prediction, for studying the misses.

### 🇲🇦 Botola study (Dec 22)

The Botola is priced by the cross-league models, whose goal level is shared by every league, and the high-scoring big leagues set it. Walk-forward on 299 Botola games (Sept 2025 – Dec 2026, each predicted from data before it): the brain expected **2.50 goals a game, real 2.16**; Over 2.5 said 45.7%, happened 36.8%; draws said 26.8%, happened **33.8%**. Fix (`Brain.league_cal`): the Botola's own goal level and draw level, learned from its last 200 out-of-sample predictions (shrunk toward no change; seeded from this walk-forward). Result: score log-loss 2.6332 → 2.6184, 1X2 log-loss 1.0664 → 1.0629, Over 2.5 said 40.9%, draws said 29.5%; better on 2026-27 alone too. Right now: home goals ×0.91, away ×0.96, a little more weight on draws.

### 🧠 What the Dec 20-21 results taught it

- **This season scores more.** The top five leagues average **3.07 goals a game** in 2026-27 (2.77-2.89 the three seasons before) and the live record showed it: Over 2.5 said 54%, happened 69%. The brain fits on several seasons, so it lagged. It now learns the goal level from its own out-of-sample predictions (`Brain.goal_factor`: actual/expected goals over the last 400 graded games, shrunk toward 1, seeded with a walk-forward of this season in `data/goal_seed.json`). Walk-forward test, 706 games of 2026-27 predicted from data before each one: score log-loss 3.0613 → 3.0581, Over 2.5 said 53.8% → 56.2% (happened 58.4%), 1X2 unchanged; on the stable 2024-26 seasons it changes nothing (2.9048 → 2.9047).
- **The 1-1 rule stays.** Picking 1-1 in close games still hits more exact scores than forcing a winner's score (12.2% vs 10.8% in 2024-26, 11.6% vs 10.3% in 2026-27).
- **Cleaned record.** 58 of the first 97 graded "live" predictions had been logged after their games were played (the fixture source kept long-played games with missing results as upcoming). They are flagged `late`, never logged again (past fixtures are skipped) and no longer count anywhere. On the 39 genuine ones: winner pick 64%, The Call 35/39.
- **A call can't change after kick-off.** Only the live board, for games its feed still shows as not started, may refresh a logged prediction.

### 🧠 What the misses taught it (Dec 20 study)

- **Winner-pick misses**: most are draws (a draw is almost never the single likeliest result, so a winner pick can't call it), the rest close games: the brain was 47% sure on its misses vs 54% on its hits. That's why The Call exists.
- **Tried on 3,437 unseen games and rejected (no gain)**: lineup strength / rotation for the result and goals, rest days and short rest, extra draw shaping, league goal scaling, team form and home-advantage residuals, per-market call recalibration. The match model is already calibrated, so nothing was force-fitted.
- **Player picks were the real weak spot** (see below) and got fixed.

## ⚽🟨 Player predictions and the ⭐ special

For every upcoming game the board lists the 3 likeliest scorers and the 2 likeliest yellow cards, from each player's own season numbers (ESPN's roster feed): his share of the team's attack (35% real goals, 65% shot-based xG, plus a position prior), how likely he is to play (starts and sub appearances, injured = 0) and the match model's expected goals; cards come from his yellows per game pulled hard toward his position's norm. The match page shows the full player table with a yellow-card column.

- **Confirmed lineups**: inside the last 90 minutes the board reads ESPN's match lineup. Starters count fully, the bench 30%, everyone else zero (✅ confirmed XI on the board).
- **Backtest** (rebuilt from 3,504 ESPN match sheets, top-5 leagues 2024-26: 6,218 team-games, tuned on the first half, tested on the second):

  | | scorers: top pick said → landed | log loss | cards: top pick said → landed | log loss |
  |---|---|---|---|---|
  | first version | 24% → 18% (overconfident) | 0.1722 | 23% → 15% (overconfident) | 0.2520 |
  | retuned | 19% → 18% | 0.1655 | 17% → 16% | 0.2464 |
  | retuned + confirmed lineup | **21% → 22%** | **0.1490** | **19% → 19%** | **0.2222** |

  Cards it used to rate 40-60% happened only 21% of the time; card rates are now pulled 50 games toward measured position norms (was 6).

- ⭐ **Special**: a player to score **and** his team to win. It backs the side the brain likes (against the table when it has a bold call, marked 🔥), so it is the bold, winner-plus-player call. It is also a fourth slip type with its own odds; the 🔄 swap button can also swap a leg to "player to score" or "player yellow card".
- They are also graded live: the track record shows how many picked scorers and cards actually happened against what the brain expected.

## 🌍 African club cups

The CAF Champions League and CAF Confederation Cup are on the board, in the gate and in the brain (they use the same cross-league logic as the European cups: global ratings, no domestic table). Moroccan clubs such as Raja and Wydad are linked to their Botola Pro form, so a game like Al Ahly v Raja is priced from both. ESPN's CAF history only goes back to late November 2026, so these ratings are young and lean on league strength priors: treat them as less certain than the big-five predictions.

## ⏱️ When the board runs (and when it doesn't)

The board only works around games, so nothing is spent while no football is on:

- A 3-second **gate** (`python -m football_ai.gate`) wakes every 10 minutes between 10:00 and 22:00 UTC and asks ESPN and TheSportsDB one question: is any game within **75 minutes of kick-off**, being played, or still settling (up to 2.5 h after kick-off)?
- No: it stops there. No install, no build, no deploy.
- Yes: the full board builds and then re-books itself every 5 minutes until the last result is in. When nothing is left the board reports "delay 0" and the chain ends until the gate wakes it again.
- The "Run workflow" button always builds once. Kill switch: set the repo variable `AUTOPILOT=off`.
- If every feed is down the gate says "open" rather than silently stopping the brain.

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
* **Performance (brain v3)**: rates teams on *how they play*, not just results: half real goals,
  half shot-based expected goals (each shot on target ≈ 0.32 goals, fitted on 10,000+ matches).
  It's the most trusted expert on European nights.
* **Betting market**: when the feed has odds, the implied expected goals become a fifth expert.
* Blended in log-goal space. Trust is **learned online** (Hedge / multiplicative weights), separately for
  league games and European nights: whichever expert has been predicting better lately gets more trust.
  Starting trust comes from the walk-forward backtest (`backtest --seed N`), regularised toward equal
  weights because unregularised "optimal" weights lost out of sample.

**Live engine**: exact minute-by-minute Markov chain over the scoreline:
goal rate rises through the match (~55% of goals after half-time), ~7 minutes of second-half stoppage,
**game state** (trailing side pushes, leader sits back), **red cards** (−33% own / +50% opponent per card),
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
Domestic, top 5 leagues, 1,718 matches:

| model | accuracy | RPS ↓ | log loss ↓ | exact score |
|---|---|---|---|---|
| baseline (league frequencies) | 43.9% | 0.2294 | 1.074 | – |
| Dixon-Coles (league) | 51.6% | 0.2033 | 0.997 | 12.5% |
| Elo (league) | 51.0% | 0.2034 | 0.997 | 11.7% |
| Dixon-Coles (global) | 51.3% | 0.2028 | 0.995 | 13.0% |
| Elo (global) | 51.7% | 0.2030 | 0.996 | 11.3% |
| Performance (shots + goals) | 51.9% | 0.2029 | 0.997 | 12.2% |
| **blend v3 (shipped)** | **51.7%** | **0.2023** | **0.9945** | **13.0%** |

European cups (UCL / UEL / UECL), 517 matches:

| model | accuracy | RPS ↓ | log loss ↓ | exact score |
|---|---|---|---|---|
| baseline | 48.9% | 0.2357 | 1.029 | – |
| Dixon-Coles (global) | 56.5% | 0.2106 | 0.964 | 9.9% |
| Performance (shots + goals) | 58.8% | 0.2079 | 0.957 | 11.6% |
| **blend v3 (shipped)** | **57.1%** | **0.2083** | **0.954** | **10.8%** |

Botola Pro, 234 matches (results only, no shot data):

| model | accuracy | RPS ↓ | log loss ↓ | exact score |
|---|---|---|---|---|
| baseline | 38.0% | 0.2183 | 1.097 | – |
| **blend v3 (shipped)** | **41.5%** | **0.2085** | **1.069** | **18.4%** |

**Brain v3.1 upgrades** (each kept only because it won its backtest):
* **100% independent.** Bookmaker odds are never mixed into the prediction; they're only shown beside it and
  scored against it. Every call is the brain's own.
* **🔥 Bold calls.** When the brain backs the team that is at least 0.3 points per game *lower* in the table,
  the board flags it. In 2025-26 (130 such calls) the brain was right 42% of the time, the table pick only 30%.
  The track record keeps a live scorecard for them.
* **In-play recalibrated** on 1,383 goal and red-card timelines: second-half stoppage is ~7.3 minutes now,
  leaders sit back harder, and a red card costs ~33% of a side's scoring and gives the opponent ~50% more.
  Late-game log loss: 85' 0.453 → 0.446, 88' 0.412 → 0.401.
* **European nights:** extra home advantage and a fixture-congestion penalty for cross-league games
  (log loss 0.9534 → 0.9506, RPS 0.2083 → 0.2072; the 1X2 hit rate moved 57.1% → 55.9%, within noise).
* Tested and **rejected**: short-memory "form" ratings, a recalibration layer for league games (no gain).

Botola is the hardest league here to call: lots of draws and evenly matched teams. Blend weights and
the European draw correction are cross-fitted on time halves (fit on one, scored on the other), so
these numbers are honest. The board also tracks **brain vs bookmakers** on the same graded matches.

## Data
Results come from [openfootball/football.json](https://github.com/openfootball/football.json) (free, open),
cached in `data/raw/`. It is community-maintained and can lag real time. Use `add-result` to fill gaps.
No scorer data is included: copy `data/squads.example.json` → `data/squads.json` with real player xG/90
or goal shares to get named scorer markets (otherwise you get clearly labelled position estimates).

## Files
`football_ai/` → `data.py` (feed) · `models.py` (Dixon-Coles, Elo) · `markets.py` · `live.py` (in-play chain) ·
`events.py` (VAR/cards/corners) · `players.py` (scorers) · `brain.py` (agent, learning, backtest, tuning) ·
`report.py` (match dashboard) · `feeds.py` (live feed + odds) · `world.py` (cups + extra leagues, team ids) · `board.py` (live board) · `serve.py` (server) · `cli.py`. Agent memory: `data/brain.json`. Tests: `pytest`.
