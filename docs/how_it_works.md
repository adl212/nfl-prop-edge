# How the numbers are made

This walks one PrizePicks line through the whole system, from box scores to a suggested stake. The running
example is **Jonah Coleman, Rush Yards, line 70.5** (DEN @ LV, week 16). Numbers come from the Kaggle run
(version 58) and the files in `data/`. Rebuild the figures with `py docs/build_explainer_figures.py` after each pull.

```mermaid
flowchart LR
    A[nflverse box scores<br/>+ schedules, injuries,<br/>NextGen, PFR] --> B[Features per<br/>player-game]
    P[PrizePicks board<br/>main.py] --> C
    B --> C[Models on Kaggle<br/>projection, e.g. 58.4 yds]
    C --> D[Outcome distribution<br/>past errors of similar projections]
    D --> E[Raw P over<br/>28.9%]
    E --> F[Calibration<br/>graded past lines]
    F --> G[P over 41.9%<br/>P under 58.1%]
    G --> H[Entry builder<br/>correlation, payouts, Kelly]
    G -. line moves .-> R[rescore_lines.py<br/>new line, same projection]
```

| Step | Where it runs | What it produces |
|---|---|---|
| 1. Scrape the board | `main.py` (local) | every line on the board |
| 2. Build features | Kaggle notebook, sections 3–7 | one row per player-game-market |
| 3. Project the stat | Kaggle, `build_projection_predictions` | `predicted_stat` (e.g. 58.4 rush yards) |
| 4. Turn it into P(over) | Kaggle, `line_probabilities` | `p_over_raw` |
| 5. Calibrate | Kaggle, `fit_p_over_calibration` | `p_over` (the number you bet on) |
| 6. Test on past lines | Kaggle, walk-forward | `walk_forward_predictions.csv` |
| 7. Build entries | `prizepicks_probabilities.ipynb` (local) | `outputs/best_entries.csv` |
| 8. Reprice moved lines | `rescore_lines.py` (local) | same projections, new P(over) |

All model fitting happens on Kaggle. The local steps only apply numbers Kaggle already fitted, or simulate.

---

## 1. Features: what the model knows before kickoff

Every historical player-game becomes one row. Each feature uses **only games before that one**, so the model
never sees the result it is predicting.

| Group | Examples | Why it matters |
|---|---|---|
| Recent form | last game, mean of last 3 / 5, season mean of the stat | the baseline |
| Volume | carries, targets, snaps, routes, team shares (carry share 54% for Coleman) | most of a prop is opportunity |
| Efficiency, shrunk | yards per carry, catch rate, pulled toward a multi-season prior | small samples are noisy |
| Opponent | yards, carries, completion rate allowed (overall and to the position) | matchup |
| Game script | spread (DEN −6.5), implied team total (26), division game | favourites run more, shootouts pass more |
| Availability | share of carries/targets from teammates newly out or returning | role changes when someone is hurt |
| Injury report | practice and game status | whether the player is limited |

The model does **not** use "how he did against this opponent last time". One earlier game against the same
team (Coleman's 111 yards vs LV) is a sample of one and adds noise rather than signal.

## 2. The projection: volume × efficiency

For the big markets the model predicts the pieces separately with gradient-boosted trees (XGBoost), then
multiplies them:

| Market | Pieces |
|---|---|
| Rush Yards | carries × yards per carry |
| Pass Yards | attempts × completion rate × yards per completion |
| Receiving Yards | route snaps × targets per snap × catch rate × yards per reception |
| Rush+Rec Yds, Pass+Rush Yds | sum of the two markets |
| TDs, sacks, kicking, others | one direct model per market |

Coleman: **13.3 carries × 4.33 yards per carry ≈ 58.4 rush yards**. A final linear correction, fitted on
validation weeks, removes any average bias left after multiplying.

![Projection vs recent games](figures/01_projection_vs_games.png)

His season average is 51, his last three games average 52, and his last five average 65 (the 111-yard game
included). The 70.5 line sits above most of these, and the projection lands in the middle of his form.

## 3. From a projection to P(over)

A projection of 58.4 does not mean he gets 58.4. The model asks: *when it projected about 58 in the past, how
far off was it?* Validation errors are grouped into ten bins by projection size, because big projections miss
by more. P(over) is the share of those past outcomes that would have cleared the line:

```
threshold = (line − projection − bin mean error) / bin error spread
P(over)   = share of the bin's standardized past errors above the threshold
```

![Outcome distribution](figures/02_outcome_distribution.png)

For Coleman the spread is about 31 yards. A normal curve would give about 34% over. Rushing errors are skewed
(a few long runs, many short games), and the real error shape gives a **raw P(over) of 28.9%**.

**Count markets** (TDs, sacks, interceptions, FG made) use a negative binomial around the projected mean, so
probabilities stay whole-number aware. On a whole-number line a push is refunded, so the model scores
P(over) = P(above) / P(not a push):

![Count markets](figures/03_count_markets.png)

## 4. Calibration: making 60% mean 60%

Raw probabilities are too confident. Across 15,908 past lines, picks the raw model called 65% went over only
54% of the time. The calibration refits the raw probability against what actually happened:

```
P(over) = σ( a + b · logit(p_raw) + u[market] + Σ c_j · context_j )
```

| Term | Value | Meaning |
|---|---|---|
| a | +0.027 | slight lean toward overs |
| b | 0.194 | shrinks the raw signal to about a fifth on the logit scale |
| u[market] | e.g. Rush Yards −0.072 | some markets go under more than the model thinks |
| c_j | five line-context terms | below |

![Calibration](figures/04_calibration.png)

After calibration the points sit on the diagonal: a calibrated 53% went over about 53% of the time.
Each penalty (how far a term may move from "no change") is chosen by leaving out one week at a time and
scoring that week. A term is only used if it improves predictions on weeks it did not see.

### Line-context terms

The stat model never sees the PrizePicks line. These terms add what past lines show about the line itself:

![Calibration terms](figures/05_calibration_terms.png)

- **Line raised from the player's previous line:** catch markets go under more (PrizePicks overreacts to a
  big receiving game).
- **Line size:** the biggest lines in a market go under more often than the smallest.
- **Division games and 7+ point spreads:** slightly more unders.

### Coleman, worked through

| Piece | Value | Running logit |
|---|---|---|
| logit(raw 0.289) × b | −0.899 × 0.194 = −0.174 | −0.174 |
| + a | +0.027 | −0.147 |
| + Rush Yards market term | −0.072 | −0.220 |
| + line lowered from 73.5 (other markets) | +0.012 × −1 | −0.231 |
| + line size (near the top of Rush Yards lines) | −0.077 × 0.42 | −0.264 |
| + division game | −0.065 × 1 | −0.329 |
| **σ(−0.329)** | | **P(over) 41.9%, P(under) 58.1%** |

Calibration pulled the raw 71% under back to 58%. Most of the raw signal was shrunk away, and the market and
context terms added a little under lean.

## 5. Is any of this real? The walk-forward test

To score the model honestly, the notebook replays the past. The season is cut into 4-week blocks. For each
block, every model is refit using only games before it, then prices that block's real PrizePicks lines. Those
are lines the model never saw, priced with only what it knew at the time.

| Measure | Result |
|---|---|
| Past lines scored | 15,908 over 19 weeks |
| Picks that hit (raw lean) | 53.0% vs 51.3% for "always under" |
| AUC (0.5 = coin flip) | 0.539 |

The edge is small but real, and it grows with confidence:

![Hit rate by confidence](figures/06_hit_rate_by_confidence.png)

The entry builder only uses markets where the model reliably beats a coin flip. That means the 5th percentile
of a week-by-week bootstrap of AUC is above 0.5, with at least 100 lines over at least 6 weeks:

![Market skill](figures/07_market_skill.png)

## 6. Entries: from leg probabilities to a stake

**Break-even.** An entry pays a multiplier on the number of legs hit. Solving "expected return = 1" gives the
hit rate each leg needs:

![Entries](figures/08_entries.png)

Flex 5 and Flex 6 need about 54.2–54.3% per leg, the lowest of any entry. Power 2 needs 57.7%.

**Correlation.** Legs in the same game move together: a QB's passing yards and his receiver's yards, for
example, or two players in a blowout. The builder simulates 60,000 games per entry with a Gaussian copula.
Each leg gets a normal draw, the draws are correlated pair by pair, and a leg hits when its draw falls below
its probability. Pair correlations blend:

- nflverse role tables (e.g. QB pass yards × WR1 receiving yards), scaled by 0.8;
- the correlation actually seen between graded PrizePicks lines of those two markets, weighted by
  n / (n + 1000) pairs;
- 0 for legs in different games.

Positive correlation makes "all hit" and "few hit" both likelier. That helps entries that pay mostly on a
perfect card. The right-hand chart is a teaching example (every pair at ρ = 0.10); a real entry spread
across games has most pairs at 0.

**Ranking and stake.** Entries are ranked by **Kelly growth**: the expected log growth of your bankroll at the
best stake. That rewards steady entries over lottery tickets, which is why Flex 5 usually beats 6-leg entries.
The suggested stake is a quarter of the Kelly stake:

![Kelly](figures/09_kelly.png)

Growth peaks at the Kelly stake and turns negative if you bet about twice that. The probabilities carry
error, so a quarter Kelly keeps nearly half the growth for a fraction of the risk.

## 7. When lines move: rescoring without retraining

The projection does not depend on the line. When PrizePicks moves a line mid-week, `rescore_lines.py` keeps
the Kaggle projection and reads P(over) off at the new line, using the same error shape and calibration:

![Rescoring](figures/10_rescoring.png)

It also adds a **line-move term**: past lines priced at their last pre-game line show whether lines that
moved up (or down) beat the moved number. That term is fitted on Kaggle and used only if it helps on held-out
weeks. Injury news does not reach a rescore (the projections stay as of the Kaggle run), so re-run the
pipeline after a major status change.

## 8. What to expect

- Calibrated probabilities rarely go past 60%. That is the honest size of the edge, not a bug.
- The model's top 20% of picks hit about 57% on past lines. Treat a listed 58% as roughly 55–57%.
- Most picks are unders. PrizePicks lines sit slightly above the typical outcome (48.6% of past lines went
  over), stat lines are right-skewed, and the context terms lean under.
- Payouts change. Check the multipliers in the app; a reduced payout (e.g. Flex 5 at 8x instead of 10x)
  can wipe out the edge.
