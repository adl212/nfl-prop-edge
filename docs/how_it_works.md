# How the numbers are made

This walks one PrizePicks line through the whole system, from box scores to a suggested stake. The running
example is **Jonah Coleman, Rush Yards, line 70.5** (DEN @ LV, week 16). Numbers come from the Kaggle run
(version 59) and the files in `data/`. Rebuild the figures with `py docs/build_explainer_figures.py` after each pull.

The edge this finds is real but small: about 2 points over always taking the under, measured on one season.
Caveats are marked where they apply, and [Known limitations](#known-limitations) at the end lists the
weaknesses a statistician would raise. Read it before sizing bets.

```mermaid
flowchart LR
    A[nflverse box scores<br/>+ schedules, injuries,<br/>NextGen, PFR] --> B[Features per<br/>player-game]
    P[PrizePicks board<br/>step1_scrape_board.py] --> C
    B --> C[Models on Kaggle<br/>projection, e.g. 58.7 yds]
    C --> D[Outcome distribution<br/>past errors of similar projections]
    D --> E[Raw P over<br/>28.8%]
    E --> F[Calibration<br/>graded past lines]
    F --> G[P over 41.8%<br/>P under 58.2%]
    G --> H[Entry builder<br/>correlation, payouts, Kelly]
    G -. line moves .-> R[rescore_lines.py<br/>new line, same projection]
```

| Step | Where it runs | What it produces |
|---|---|---|
| 1. Scrape the board | `kaggle_pipeline/step1_scrape_board.py` (local) | every line on the board |
| 2. Build features | Kaggle notebook, sections 3–7 | one row per player-game-market |
| 3. Project the stat | Kaggle, `build_projection_predictions` | `predicted_stat` (e.g. 58.7 rush yards) |
| 4. Turn it into P(over) | Kaggle, `line_probabilities` | `p_over_raw` |
| 5. Calibrate | Kaggle, `fit_p_over_calibration` | `p_over` (the number you bet on) |
| 6. Test on past lines | Kaggle, walk-forward | `walk_forward_predictions.csv` |
| 7. Build entries | `predictions/prizepicks_probabilities.ipynb` (local) | `outputs/best_entries.csv` |
| 8. Reprice moved lines | `predictions/rescore_lines.py` (local) | same projections, new P(over) |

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

The injury report counts only once it is public: from 6 pm Eastern two days before kickoff (one day before for
Wednesday to Friday games). Before that, the last two rows of the table are marked "not published yet", which is
different from "nobody is hurt". Half of the training rows have their report hidden, so the model learns both cases.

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

Coleman: **13.2 carries × 4.38 yards per carry ≈ 58 rush yards**. A final linear correction, fitted on
validation weeks, removes any average bias left after multiplying, which brings him to 58.7.

![Projection vs recent games](figures/01_projection_vs_games.png)

His season average is 51, his last three games average 52, and his last five average 65 (the 111-yard game
included). The 70.5 line sits above most of these, and the projection lands in the middle of his form.

## 3. From a projection to P(over)

A projection of 58.7 does not mean he gets 58.7. The model asks: *when it projected about 58 in the past, how
far off was it?* Validation errors are grouped into ten bins by projection size, because big projections miss
by more. P(over) is the share of those past outcomes that would have cleared the line:

```
threshold = (line − projection − bin mean error) / bin error spread
P(over)   = share of the bin's standardized past errors above the threshold
```

![Outcome distribution](figures/02_outcome_distribution.png)

For Coleman the spread is about 31 yards. A normal curve would give about 34% over. Rushing errors are skewed
(a few long runs, many short games), and the real error shape gives a **raw P(over) of 28.8%**.

> **Caveat:** every player in the same projection range gets the same error shape, so a boom-or-bust back
> and a steady one get identical spreads. Combined markets (Rush+Rec Yds, Pass+Rush Yds) assume the two parts'
> errors are independent, which they probably are not (a big game tends to be big on both).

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
| b | 0.197 | shrinks the raw signal to about a fifth on the logit scale |
| u[market] | e.g. Rush Yards −0.073 | some markets go under more than the model thinks |
| c_j | five line-context terms | below |

![Calibration](figures/04_calibration.png)

After calibration the points sit on the diagonal: a calibrated 53% went over about 53% of the time.
Each penalty (how far a term may move from "no change") is chosen by leaving out one week at a time and
scoring that week. A term is only used if it improves predictions on weeks it did not see.

> **Caveat: this chart is partly in-sample.** The calibration was fitted on these same 15,908 lines; only the
> penalties were chosen on held-out weeks. Points landing on the diagonal is close to guaranteed, so the
> chart shows what calibration does, not proof that it works on new weeks.

The size of the slope is itself a warning. b = 0.19 means about 80% of the raw signal is discarded. The raw
model is badly overconfident: on past lines its raw probabilities score *worse* than always predicting the
base rate (log loss 0.708 vs 0.693). Either the error spread from step 3 is too narrow, or most of the gap
between projection and line is the model's own error rather than the line's. Calibration hides this problem;
it does not fix it (see [Known limitations](#known-limitations)).

### Line-context terms

The stat model never sees the PrizePicks line. These terms add what past lines show about the line itself:

![Calibration terms](figures/05_calibration_terms.png)

- **Line raised from the player's previous line:** catch markets go under more (PrizePicks overreacts to a
  big receiving game).
- **Line size:** the biggest lines in a market go under more often than the smallest.
- **Division games and 7+ point spreads:** slightly more unders.

> **Caveat: these terms were found on the same data they are scored on.** They came from exploring the
> past lines in `evaluation/historical_lines.ipynb`, then were fitted and checked on those same lines.
> Leaving one week out guards against overfitting a term's size, not against having picked which terms to
> test after looking. Together they improve held-out log loss only from 0.6911 to 0.6906.

### Coleman, worked through

| Piece | Value | Running logit |
|---|---|---|
| logit(raw 0.288) × b | −0.903 × 0.197 = −0.178 | −0.178 |
| + a | +0.027 | −0.151 |
| + Rush Yards market term | −0.073 | −0.224 |
| + line lowered from 73.5 (other markets) | +0.012 × −1 | −0.235 |
| + line size (near the top of Rush Yards lines) | −0.077 × 0.42 | −0.267 |
| + division game | −0.065 × 1 | −0.332 |
| **σ(−0.332)** | | **P(over) 41.8%, P(under) 58.2%** |

Calibration pulled the raw 71% under back to 58%. Most of the raw signal was shrunk away, and the market and
context terms added a little under lean.

## 5. Is any of this real? The walk-forward test

To score the model honestly, the notebook replays the past. The season is cut into 4-week blocks. For each
block, every model is refit using only games before it, then prices that block's real PrizePicks lines. Those
are lines the model never saw. Each is priced with what was public when it was posted, and again at its last value
before kickoff with what was public by then.

> **The numbers in this guide are from before the timing fix.** Until then, every past line was priced with the
> *final* injury report, although about three in four were posted before it came out. The next full Kaggle run
> replaces them. It prints the hit rates side by side: first line, last line, and the old method.

Lines in the same week rise and fall together (weather, scoring environment, how PrizePicks set the week),
so 15,908 lines carry far less information than 15,908 independent coin flips. The error bars below
resample **whole weeks** (2,000 draws over 19 weeks) rather than single lines.

| Measure | Result |
|---|---|
| Past lines scored | 15,908 over 19 weeks |
| Picks that hit (raw lean) | 53.0% |
| Always take the under (simplest baseline) | 51.3% |
| Model minus always-under | +1.7 points (95%: +0.5 to +2.8) |
| Under on any line above its market's median (simple rule) | 52.6% |
| AUC (0.5 = coin flip) | 0.539 |
| Log loss: raw / calibrated on held-out weeks / base rate (lower is better) | 0.708 / 0.691 / 0.693 |

The edge over the baselines is real but thin. Its weakest point: the raw probabilities alone score worse
than the base rate, and calibrated ones beat it by only 0.002. The skill is in the *ranking* of lines, not
in the raw probability values. It shows most clearly in the most confident picks:

![Hit rate by confidence](figures/06_hit_rate_by_confidence.png)

The top 20% hit 57.1% (95%: about 54.5–59.5%) against 52.4% for always-under on those same lines, so the
model adds something beyond "take unders". The bottom 60% is close to a coin flip.

> **Caveats on this test.**
> - Confidence tiers use the calibrated probability, and the calibration was fitted on these lines.
> - The walk-forward refits each model on earlier games, but the model settings (tree counts, feature
>   lists) were chosen with later weeks in view. That leak is small but points the same way as the others.
> - Spreads and totals are close to their closing values, which an early line could not know. No free source has the
>   earlier ones, so the run repeats the whole test without them to show how much they matter.
> - Practice reports from before the final report are treated as hidden, because nflverse no longer dates them. Early
>   lines may therefore be scored with slightly less than was known.
> - 19 weeks is one season. A 2-point edge measured over one season could shrink a lot in the next.

How well the model ranks lines differs by market. Below, a market is blue when the 5th percentile of a
week-by-week bootstrap of its AUC is above 0.5 (with at least 100 lines over at least 6 weeks):

![Market skill](figures/07_market_skill.png)

The entry builder used to take legs only from the blue markets (`USE_BEST_MARKETS`). The hold-out check
(below) showed that this filter does not carry over to new weeks, so it is now off and legs come from every
market the model prices.

> **Caveat: picking markets on this data inflates their record.** These markets look good partly *because*
> they were picked on these lines. Out of 17 tries, about one weak market can pass by luck. Small markets are
> the most suspect: Sacks Taken (AUC 0.64 on 265 lines) and Anytime TDs (169 lines). The same effect applies
> to legs: choosing the best ~10 of 300 picks favours those whose estimates ran high, so their true hit rate
> is lower than listed.

### The hold-out check

Everything above was chosen and scored on the same 19 weeks. `evaluation/holdout_check.py` repeats the choices on the
first 14 weeks only (calibration, context terms, the market list), then scores once on weeks 10–14 of 2026
(4,331 lines) that those choices never saw:

| On the held-out weeks | Result |
|---|---|
| Calibrated picks | 53.5% vs 50.5% always-under (+3.0 points, 95%: +0.4 to +4.9) |
| Log loss: calibrated / base rate / raw | 0.6907 / 0.6934 / 0.7052 |
| Markets chosen on early weeks vs rejected | 53.5% vs 53.5% |
| Top picks, all markets | 55.6% (95%: 52.4–59.1%) |
| Top picks, chosen markets only | 54.6% (95%: 50.2–58.9%) |

The edge and the calibration hold up on new weeks. The market filter does not, and the top picks shrink from
57.1% (in-sample) to about 55–56%, just above Flex 5's 54.3% break-even.

`evaluation/second_stage.py` also tested a richer calibration on the same weeks: one weight per market, plus the
player's season and last-3 averages against the line, plus the size of the line move. It did not beat the
current calibration (log loss 0.6913 vs 0.6907). The form inputs got weights of about zero: once the line and
the model's opinion are known, a player's recent averages add nothing, because PrizePicks already prices them.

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

> **Caveat: EV is very sensitive to the inputs.** A correlation of only 0.10 on every pair moves a Flex 5
> from +11% to +39% EV. The correlations are uncertain: role tables scaled by a chosen 0.8, blended with
> noisy estimates from past lines, through an approximate conversion from yes/no outcomes. Leg probabilities
> matter just as much: the same Flex 5 at 56% per leg is +11%, at 55% it is +5%, and at 54% it loses about
> 2%. That 2-point swing is about the size of the uncertainty in the leg probabilities themselves. Treat
> same-game stacks with extra suspicion, and prefer entries whose edge does not depend on correlation.

**Ranking and stake.** Entries are ranked by **Kelly growth**: the expected log growth of your bankroll at the
best stake. That rewards steady entries over lottery tickets, which is why Flex 5 usually beats 6-leg entries.
The suggested stake is a quarter of the Kelly stake:

![Kelly](figures/09_kelly.png)

Growth peaks at the Kelly stake and turns negative if you bet about twice that. Kelly assumes the leg
probabilities are exact; here the margin over break-even (54.3% for Flex 5) is about as large as their
error. If the true rate is 55% while the model says 57%, the stake you'd bet (Kelly 4.5% of bankroll) is about 4–5× the right one (1.0%).
Quarter Kelly is the protection against that, not an optional extra: it keeps nearly half the growth if the
probabilities are right, and limits the damage if they are optimistic.

## 7. When lines move: rescoring without retraining

The projection does not depend on the line. When PrizePicks moves a line mid-week, `predictions/rescore_lines.py` keeps
the Kaggle projection and reads P(over) off at the new line, using the same error shape and calibration:

![Rescoring](figures/10_rescoring.png)

It also adds a **line-move term**: past lines priced at their last pre-game line show whether lines that
moved up (or down) beat the moved number. That term is fitted on Kaggle and used only if it helps on held-out
weeks. In version 59 it did not: across 6,439 past lines that moved, raised lines went over 48.1% (calibrated
prediction at the new line: 47.8%) and lowered lines 50.6% (49.4%). Repricing at the new line already captures
the move, so the term is off and a rescore is just the reprice. Injury news does not reach a rescore (the projections stay as of the Kaggle run), so re-run the
pipeline after a major status change.

## 8. What to expect

- Calibrated probabilities rarely go past 60%. That is the honest size of the edge, not a bug.
- The model's top 20% of picks hit about 57% on past lines (95%: 54.5–59.5%), one season of data. Treat a
  listed 58% as roughly 55–57%, and remember Flex 5 breaks even at 54.3%.
- Most picks are unders. PrizePicks lines sit slightly above the typical outcome (48.6% of past lines went
  over), stat lines are right-skewed, and the context terms lean under. Always-under alone hits 51.3%; the
  model's value is in *which* unders (and occasional overs) it picks.
- Payouts change. Check the multipliers in the app; a reduced payout (e.g. Flex 5 at 8x instead of 10x)
  can wipe out the edge.

## Known limitations

Ordered by how much they could matter.

1. **The raw model is overconfident, and the line is not an input.** The model projects the stat without
   seeing the PrizePicks line, which is the market's own estimate built from more information. Calibration
   then discards about 80% of the raw signal. A cleaner design would model the outcome given both the
   projection and the line, or include the line as a feature, so the shrinkage happens inside the model.
2. **Several "out-of-sample" results are partly in-sample.** The calibration, the context terms and the
   market list were all chosen using the same 19 weeks they are scored on. The hold-out check repeats those
   choices on 14 weeks and scores 5 later ones: the edge and calibration held, the market filter did not (now
   off). Only 5 held-out weeks exist so far, so its intervals are wide.
3. **Selection inflates the top picks.** Choosing the best markets and the best legs favours estimates that
   ran high. Expect real hit rates below the listed probabilities, most of all for small markets.
4. **Entry EV rests on uncertain correlations and probabilities.** Small changes in either (0.10 correlation,
   2 points of hit rate) move a Flex 5 from losing to strongly winning. A sensitivity check (correlations
   halved, legs shaded down 2 points) would show which entries stay positive.
5. **One error shape per projection range.** Player-specific variance and the dependence between the parts
   of combined markets are not modelled.
6. **No profit record at real payouts.** The tests report hit rates. There is no week-by-week profit record of
   the recommended entries at the payouts actually offered. An earlier backtest had legs hitting 59–60%,
   above anything the model predicts, which points to luck in that sample.
7. **Closing spreads in the past-lines test.** Spreads and totals from the time a line was posted are only available
   from now on: each scrape saves them, with the injury report, in `data/pregame_info/`.
8. **One season.** All results come from 19 weeks of one season. The edge, the context terms and the market
   list may not carry over.

Done: a held-out set of recent weeks (`evaluation/holdout_check.py`) and a richer second stage with the line as an input
(`evaluation/second_stage.py`, no improvement yet). Still planned: a sensitivity column in the entry builder.
