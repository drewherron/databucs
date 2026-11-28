# Plate-appearance simulator and matchup rankings

The recommender values one pitch at a time. The simulator plays out whole plate
appearances, count by count, so it can say how each Pirates pitcher fares against each
batter: runs per plate appearance, strikeout and walk rates, and pitches thrown. Averaged
over a lineup, that ranks the staff for a series.

It runs as the `simulate_matchups` task after `recommend_pitches` in the same job, and
writes `<ml schema>.matchup_simulations`.

## How it works

`recommender/simulate.py`:

- **Exact, not sampled.** A plate appearance has twelve counts, and each pitch either moves
  to a later count or ends it. Working backwards from 3-2 to 0-0 gives exact expected
  values with no random noise.
- **Transitions:** a ball adds a ball (a walk at three balls); a called strike or whiff
  adds a strike (a strikeout at two strikes); a foul adds a strike, or repeats the count
  with two strikes; a hit by pitch or a ball in play ends it. A repeated two-strike count
  is solved exactly: the value is divided by 1 − P(foul).
- **Inputs** come from the batch table, so the simulator and the report value pitches the
  same way:
  - each option's result probabilities (`p_<result>`), at every count
  - the pitcher's usual mix's result probabilities (`usual_p_<result>`), at every count
  - the run value of each result at each count (the recommender's run values)

  To cover all twelve counts, the bases-empty, one-out scenarios now include every count
  (14 scenarios in all). The job checks that each option's probabilities and run values
  give back the table's expected run value (largest gap on the demo: 8e-17).
- **Run value** of a plate appearance is the sum of its pitches' run values: runs above
  average from 0-0, positive good for the batter. It's relative to the run expectancy
  before the plate appearance, so it reads as "runs per plate appearance better or worse
  than an average matchup".

### Policies

| Policy | At each count the pitcher throws |
|---|---|
| `usual` | his usual mix there, at his real landing spots |
| `recommended` | the report's top option (lowest one-pitch expected run value) |
| `best` | the option with the lowest run value over the rest of the plate appearance, using his own later counts rather than league run expectancy (dynamic programming) |

## Output: `matchup_simulations`

One row per team × opponent × series start × pitcher × batter × policy, with the batch
table's labels (names, lineup spot, sides, probable starter) and:

| Column | Meaning |
|---|---|
| `run_value` | expected runs above average for the plate appearance |
| `p_strikeout`, `p_walk`, `p_hit_by_pitch`, `p_out`, `p_single`, `p_double`, `p_triple`, `p_home_run` | how it ends; they sum to 1 |
| `pitches` | expected pitches thrown |
| `first_pitch_type`, `first_pitch_zone` | the policy's 0-0 choice (empty for `usual`) |
| `outs`, `base_state` | the starting state (1 out, bases empty) |

## Results: demo on the Pirates at Detroit, 2026-09-25

15 pitchers × 14 batters × 3 policies (630 rows). Averages over the projected lineup, per
100 plate appearances:

| Pitcher | Runs (usual) | K% | BB% | Pitches/PA | Gain, recommended | Gain, best |
|---|---|---|---|---|---|---|
| Jared Jones | −1.91 | 28.0 | 8.8 | 3.91 | 2.99 | 3.34 |
| Mason Montgomery | −1.76 | 29.4 | 9.0 | 3.92 | 2.48 | 2.74 |
| Paul Skenes | −1.30 | 24.6 | 8.2 | 3.93 | 2.25 | 2.45 |
| Wilber Dotel | −0.70 | 22.6 | 7.3 | 3.78 | 2.15 | 2.27 |
| Carmen Mlodzinski | −0.47 | 20.5 | 6.4 | 3.69 | 2.20 | 2.33 |
| … | | | | | | |
| Brandon Eisert | +0.95 | 24.0 | 12.5 | 3.93 | 3.18 | 3.30 |
| Khristian Curtis | +1.18 | 18.4 | 14.1 | 3.84 | 3.93 | 4.07 |

**Checked against what they really did in 2026** (13 pitchers with at least 100 plate
appearances before the series; real rates are against all batters, simulated against
Detroit's lineup):

| | Correlation | Spread (sd), simulated | Spread, real | Mean, simulated | Mean, real |
|---|---|---|---|---|---|
| K% | 0.86 | 2.7 | 4.8 | 24.4 | 26.4 |
| BB% | 0.55 | 2.2 | 1.9 | 9.9 | 9.3 |

What it shows:
- **The order is mostly right, and the simulated rates are closer together than the real
  ones.** Montgomery strikes out 37.8% in reality and 29.4% in the simulation; Skenes 28.0%
  and 24.6%. Part of that is correct: real rates over a few hundred plate appearances
  include luck, and a forecast that isn't perfectly accurate should be pulled toward the
  average (an honest forecast's spread is about its accuracy times the true spread). So
  the thing to improve is accuracy, and the spread follows. The forward test below
  measures both without the same-season advantage. With the earlier models the K%
  correlation here was 0.71, the simulated spread 2.0, and Skenes ranked fifth.
- **Following the report's top option every pitch gains 2–5 runs per 100 plate
  appearances** over the usual mix. That's an upper bound: options assume a league-average
  miss while the usual mix is valued at where his pitches really landed (see
  [recommender.md](recommender.md)), and a pitcher who throws the same thing every time in
  a count would be predictable, which the models can't see.
- **One pitch at a time is nearly as good as planning the whole plate appearance:**
  `best` adds only 0.1–0.4 runs per 100 over `recommended`. Run expectancy by count
  already prices in what comes later, so the report's per-pitch ranking doesn't need a
  plan to be useful.
- Wilder relievers (Doval, Soto, Ramírez, Curtis) get the biggest gains: their usual mix
  walks 12–14% of these batters, and the recommended options throw more strikes.

## Forward-in-time test

Comparing the simulation with the same season's results can be passed by cheating: give
the models a pitcher's own season results as a feature, and his simulated rates will match
them without the model learning anything. The forward test can't be passed that way. It
builds everything as of a date and scores what happens after it.

`forward_test` job (`jobs/forward_test.py`, `models/forward_test.py`):
- **As of 2026-07-01:** the 60 pitchers with the most plate appearances after the date,
  among those with at least 150 on each side of it. A panel of the 9 hitters with the most
  plate appearances before it.
- **Scored and simulated** with `recommend_pitches` (the 12 simulator counts only) and
  `simulate_matchups`, into `forward_test_option_scores` and `forward_test_simulations`, so
  the dashboard's tables aren't touched. `model_alias` picks the outcome models, so a
  challenger can take the same test.
- **Compared** with each pitcher's K% and BB% from July 1 to the end of the season, and
  logged to the `outcome_models` MLflow experiment.
- **Two references:**
  - *Naive:* his own rate before July 1, used as the forecast.
  - *True spread:* the real rates' spread with the binomial noise of a few hundred plate
    appearances removed. A perfect forecast would have this spread.

Baseline, the current @champion models (60 pitchers):

| | Correlation, simulated | Correlation, naive | Mean, simulated | Mean, real | Spread, simulated | Spread, real (true) |
|---|---|---|---|---|---|---|
| K% | 0.61 | 0.71 | 23.0 | 23.5 | 3.3 | 5.7 (5.3) |
| BB% | 0.45 | 0.44 | 8.7 | 7.7 | 2.0 | 2.3 (1.8) |

- **Strikeouts are where the models fall short.** They forecast worse than the naive rate
  (0.61 vs 0.71). Their spread is about 60% of the true spread; a forecast with this
  accuracy should be narrower than the truth, but not by that much.
- **Walks are fine.** The models match the naive forecast, and their spread is about right.
  They run about 1 point high, partly because the hitter panel isn't the batters the
  pitchers really faced.
- **What a change has to do to count as an improvement:** raise the K% correlation and
  spread without hurting BB%, the test-season accuracy or the within-situation backtest.

**Promoted: results-over-expected features.** Models that also see each pitch's whiff,
chase and contact results compared with the league (before the date) passed that bar:

| | Before | After | Naive |
|---|---|---|---|
| K% correlation | 0.61 | 0.70 | 0.71 |
| K% spread (true 5.3) | 3.4 | 3.7 | |
| BB% correlation | 0.45 | 0.43 | 0.44 |

Test log loss improved slightly and the backtest was unchanged. On the Detroit demo the
top option stayed the same in 57% of situations, and the shifts that remained follow real
results on established pitches: Montgomery throws more four-seamers (8.7 points more
whiffs than expected), Weaver more changeups. The one odd shift, a rookie's 25-pitch
slider becoming his top option, led to the established-pitch rule in
[recommender.md](recommender.md#options-and-scenarios). Skenes moved from fifth to third
in the rankings.

**Tried and not kept** (challengers, same test):

| | Champion | Fitted priors | Fitted priors + called strikes |
|---|---|---|---|
| K% correlation | 0.70 | 0.70 | 0.67 |
| K% spread | 3.7 | 4.0 | 3.9 |
| BB% correlation | 0.43 | 0.43 | 0.36 |

- *Fitted priors:* the results-over-expected priors fitted by empirical Bayes (see
  [features.md](features.md#pitcher_arsenal_features)) instead of chosen by judgment. No
  change in accuracy, so not worth a retrain on its own.
- *Called strikes over expected:* how often each pitch is taken for a strike compared with
  the league in the same cell. Worse on both rates. Called strikes at the edges depend on
  the catcher and umpire as much as the pitcher, so the feature is likely mostly noise.

## Dashboard

The Series prep dashboard's **Matchup rankings** page shows these numbers: pitchers ranked
by runs saved against the lineup (the negative of `run_value`, so higher is better for the
Pirates), a table of how their plate appearances end, and a pitcher × hitter grid. See
[recommender.md](recommender.md#dashboard-series-prep).

## Limitations

- **Accuracy limits the spread:** see above. Rankings are better read as an order than as
  sizes. What the models still can't see about a pitch (sequencing, deception beyond its
  recent results, command) is where better forecasts would come from.
- **One starting state:** one out, bases empty, a mid-game tie the second time through.
  Runners change both the run values and pitch choices.
- **No adaptation:** the batter doesn't adjust to a predictable pitcher, and the pitcher
  doesn't tire. Times through the order is fixed at two.
- **Lineup average:** each batter counts the same; a starter sees the top of the order
  more often.

## Running it

```bash
databricks bundle run recommend_pitches                      # scores the next series, then simulates
databricks bundle run recommend_pitches --params series_start=2026-09-25
```

`simulate-matchups` alone takes `--opponent-id` and `--series-start`; by default it
simulates the series scored most recently.
