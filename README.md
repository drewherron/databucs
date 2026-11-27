# databucs

An end-to-end data and ML platform on Databricks that produces advance-scouting reports: per-batter pitch recommendations and Pirates pitcher matchup rankings, built from public Statcast data.

> Personal project to learn Databricks. Not affiliated with the Pittsburgh Pirates or MLB.

## Status
- [x] Project setup: Asset Bundle (dev/prod), Unity Catalog schemas, CI
- [x] Statcast and MLB Stats API ingestion into bronze
- [x] Silver/gold data model ([docs/data_model.md](docs/data_model.md))
- [x] Feature tables in Unity Catalog with point-in-time lookups ([docs/features.md](docs/features.md))
- [x] Pitch outcome models and expected run value ([docs/outcome_models.md](docs/outcome_models.md))
- [x] Batch pitch recommender for the next series, with a within-situation backtest ([docs/recommender.md](docs/recommender.md))
- [x] Series prep AI/BI dashboard ([docs/requirements_pitching_coach.md](docs/requirements_pitching_coach.md))
- [x] Real-time recommender on Model Serving ([docs/serving.md](docs/serving.md))
- [x] Plate-appearance simulator ([docs/simulator.md](docs/simulator.md))
- [x] Pirates pitcher matchup rankings in the report (the dashboard's Matchup rankings page)

How it works and why, with strengths, limitations and future additions: [docs/design.md](docs/design.md).

## Layout
```
databricks.yml        # Asset Bundle config (dev/prod targets, wheel build)
resources/            # schemas, volume, jobs, pipeline, experiments, dashboard
src/databucs/
  ingestion/          # Savant + MLB Stats API clients, landing-file writer
  features/           # batter profile and pitcher arsenal feature tables
  models/             # outcome models, run values, scoring, evaluation, backtest
  recommender/        # pitch options, batch inputs, real-time engine and pyfunc
  jobs/               # job entry points
src/pipelines/        # Lakeflow declarative pipeline (SQL): bronze, silver, gold
src/dashboards/       # AI/BI series prep dashboard
docs/                 # data model, features, models, recommender, serving, design
tests/
.github/workflows/    # CI: lint + unit tests
```

## Setup
Requirements: [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install),
[uv](https://docs.astral.sh/uv/), a Databricks workspace (built on Free Edition).

```bash
uv sync                                   # local env (Python 3.12, matches serverless)
uv run pytest                             # unit tests
databricks auth login --host <workspace-url>
databricks bundle validate                # check config
databricks bundle deploy                  # deploy to dev (default target)
databricks bundle run smoke_test          # verify compute + schemas
```

Dev and prod live in the same workspace. Development mode prefixes schemas per user (`dev_<user>_bronze`), while prod uses plain names (`bronze`), all in the `workspace` catalog. Deploy prod with `databricks bundle deploy -t prod`.

## Running it

Every step is a bundle job: `databricks bundle run <job> [--params k=v,...]`. Run
`databricks bundle deploy` first whenever the code or `resources/` changed. The topic docs
explain each job in detail.

### Refresh before a series (or daily in season)

```bash
databricks bundle run ingest              # new games → bronze, silver, gold; then runs features
databricks bundle run recommend_pitches   # scores the next Pirates series, then simulates matchups
databricks bundle run register_recommender  # new snapshot for the serving endpoint
```

- `ingest` pulls the last 3 days and then starts the `features` job itself, so the feature
  tables are current when it finishes. Its daily schedule is in `ingest.job.yml`, paused.
- `recommend_pitches` finds the next series within 10 days and writes the tables the Series
  prep dashboard reads, so the dashboard is up to date when it finishes. For a past or
  specific series: `--params series_start=2026-09-25` (and `opponent_id`, `lineup`,
  `pitchers` to override the projected lineup and staff).
- `register_recommender` snapshots every player's data as of today and moves the endpoint
  `pitch-recommender-<target>` to the new version. Skip it if you don't use the endpoint.

### Retrain the outcome models

When new seasons arrive, or after changing features or model code:

1. **Rebuild features** if a feature definition changed:
   `databricks bundle run features --params full_rebuild=true`.
2. **Train as challengers**:
   `databricks bundle run train_outcome_models --params promote=never,evaluate_alias=challenger`
   (change `train_seasons` and `test_season` for a new season). This registers each model
   as `@challenger` and evaluates and backtests them.
3. **Forward test the challengers**: `databricks bundle run forward_test --params model_alias=challenger`,
   and compare with the champion's results in the `outcome_models` MLflow experiment.
4. **Compare on a real series** without touching the dashboard's tables:
   `databricks bundle run recommend_pitches --params model_alias=challenger,options_table=challenger_option_scores,simulations_table=challenger_simulations`.
5. **Promote:** for each model, move `@previous` to the current champion's version and
   `@champion` to the challenger's (Catalog Explorer → model → Aliases, or
   `databricks registered-models set-alias <ml schema>.outcome_<name> champion <version>`).
   Then rerun the series refresh above.

`promote=if_better` (the default) promotes on test log loss alone, and `promote=always`
promotes whatever was trained (for when the models' inputs change). See
[docs/outcome_models.md](docs/outcome_models.md) for why promotion rests on the forward
test.

### Roll back

Point each `outcome_<name>` model's `@champion` alias back at its `@previous` version,
then rerun `recommend_pitches` and `register_recommender`.

### Jobs

| Job | What it does | Main parameters | Docs |
|---|---|---|---|
| `smoke_test` | checks compute and schemas | | |
| `ingest` | Savant and Stats API → bronze → silver → gold, then `features` | `start_date`, `end_date` | below |
| `features` | batter profile and pitcher arsenal feature tables | `start_date`, `end_date`, `full_rebuild` | [features](docs/features.md) |
| `train_outcome_models` | trains, evaluates and backtests the 5 outcome models | `train_seasons`, `test_season`, `promote`, `evaluate_alias`, `models` | [outcome models](docs/outcome_models.md) |
| `forward_test` | simulator as of a date against later results | `as_of`, `model_alias` | [simulator](docs/simulator.md#forward-in-time-test) |
| `recommend_pitches` | pitch options for a series, then matchup simulations | `series_start`, `opponent_id`, `lineup`, `pitchers`, `model_alias` | [recommender](docs/recommender.md), [simulator](docs/simulator.md) |
| `register_recommender` | snapshot, register and serve the real-time recommender | `as_of_date` | [serving](docs/serving.md) |

## Ingestion
The `ingest` job runs two tasks:

1. **`fetch_raw`** (Python wheel) downloads raw data and writes it unchanged to the
   `bronze.landing` volume:
   - MLB Stats API schedule, one file per month, with probable pitchers and starting lineups
   - Statcast pitch-level CSV from Baseball Savant, one file per day with a completed game
     (regular season and postseason)
   - MLB Stats API teams and players, one file per season
2. **`run_lakehouse`** runs the `lakehouse` pipeline, where Auto Loader picks up new files into
   `bronze.statcast_pitches` (all columns as strings) and `bronze.statsapi_responses`
   (whole responses as `VARIANT`), and the silver tables refresh from bronze.

Landing files are content-addressed (`statcast_2025-07-04_<sha256 prefix>.csv`), so re-running
a window writes nothing new, and a corrected re-pull lands as a new file next to the old one.
Days older than the lookback window that already have a file are skipped, so an interrupted
backfill resumes where it stopped.

```bash
databricks bundle run ingest                                  # incremental: last 3 days
databricks bundle run ingest --params start_date=2025-03-01,end_date=2025-11-30   # backfill
uv run fetch-raw --landing-path ./landing --start-date 2025-07-01 --end-date 2025-07-03  # local
```

## Silver tables
- **`silver.pitches`**: one row per pitch, keyed on `(game_pk, at_bat_number, pitch_number)`,
  with typed columns and clearer names (`pitcher_id`, `outs`, `times_through_order`, ...).
  When a day has been re-pulled, only the latest file for that date is kept. Rows with a
  missing key fail the update; invalid counts, outs, or missing players are flagged by
  pipeline expectations.
- **`silver.games`**: one row per game from the schedule, with status, teams, score, venue,
  and the announced probable starters. Postponed and resumed games appear in the schedule
  more than once; the played appearance is kept. `official_date` is the date Statcast files
  the game's pitches under, so it is the date to join on.
- **`silver.lineups`**: starting lineups, one row per game, team, and batting-order spot.
- **`silver.teams`**: one row per team and season (abbreviations and divisions can change).
  Join pitches to teams through `games` team IDs, not abbreviations: Statcast relabels past
  seasons with a team's current abbreviation (`ATH` for 2023), the Stats API doesn't (`OAK`).
- **`silver.players`**: one row per player, with handedness, size, and debut date from the
  latest season the player appears in.

## Gold tables
- **`gold.fact_pitch`**: one row per pitch with names, teams, game state (count, outs,
  runners, score, times through the order), pitch traits, outcome flags (`is_swing`,
  `is_whiff`, `is_in_zone`, ...), and `run_value`.
- **`gold.ref_run_expectancy`**: average runs to the end of the half-inning by season, outs,
  runners, and count (the 0-0 rows are the standard RE24 table).

See [docs/data_model.md](docs/data_model.md) for grains, keys, and design decisions.
