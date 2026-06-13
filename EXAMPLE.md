# Worked Examples

These examples were run from the repository root with:

```bash
pip install -r requirements.txt
```

Each case has two loops:

- Without the skill: run the naive analysis and accept the headline result.
- With the skill: apply the `SKILL.md` checklist to the same code, identify the faulty logic, run the corrected analysis, and update the conclusion.

The "with skill" findings below are written as the review Codex should produce after applying the skill. There is no separate command-line auditor in this package.

## Case 1: Random Split On Bike Sharing Demand

Dataset: UCI Bike Sharing daily demand.

Task: estimate daily bike rentals from calendar and weather features.

### Without The Skill

Command:

```bash
python examples/case_01_random_split_bike_sharing/without_skill.py
```

Observed output:

```text
WITHOUT SKILL LOOP
Dataset: UCI Bike Sharing daily demand
Task: estimate bike rentals from calendar and weather features
Rows: 731
Random split MAE: 428.6 rentals
One-shot conclusion: model looks acceptable; ship the estimate.
```

The one-shot loop compares random train and test rows. For a time-dependent demand problem, that allows future seasonality and later-period distribution information into the evaluation.

### With The Skill

Skill-guided review finding:

```text
Finding: invalid temporal split.
Evidence: examples/case_01_random_split_bike_sharing/without_skill.py uses train_test_split with shuffle=True.
Why it matters: a random split mixes earlier and later dates, so the reported error is not a past-to-future estimate.
Fix: use a chronological holdout or blocked time-series split and assert train dates end before test dates begin.
```

Corrected command:

```bash
python examples/case_01_random_split_bike_sharing/with_skill.py
```

Observed output:

```text
WITH SKILL LOOP
Audit response: checklist flags the unsafe random split as a high-severity temporal split risk.
Train period: 2011-01-01 to 2012-05-25
Test period: 2012-05-26 to 2012-12-31
Chronological split MAE: 873.7 rentals
Conclusion: rerun with a chronological split before making a model-quality claim.
```

How the skill helped: it made the split policy part of the review. The random split result looked better, but it was not a valid past-to-future evaluation.

## Case 2: Future Lead Feature In Airline Passengers

Dataset: monthly airline passengers.

Task: forecast monthly passenger counts from lag features.

### Without The Skill

Command:

```bash
python examples/case_02_future_shift_airline_passengers/without_skill.py
```

Observed output:

```text
WITHOUT SKILL LOOP
Dataset: monthly airline passengers
Task: forecast monthly passengers from lag features
Test period: 1957-08-01 to 1960-11-01
Chronological test MAE with future feature: 15.8 passengers
One-shot conclusion: the model is very accurate on the holdout.
```

The one-shot loop has a chronological holdout, so it looks safer than Case 1. The problem is feature timing: a future lead column is included in the feature list.

### With The Skill

Skill-guided review finding:

```text
Finding: future feature exposed to the model.
Evidence: examples/case_02_future_shift_airline_passengers/without_skill.py builds next_month_passengers from shift(-1) and includes it in features.
Why it matters: the next month's passenger count is not known when forecasting the current month.
Fix: remove next_month_passengers from model inputs; keep only lagged or otherwise point-in-time-available features.
```

Corrected command:

```bash
python examples/case_02_future_shift_airline_passengers/with_skill.py
```

Observed output:

```text
WITH SKILL LOOP
Audit response: checklist flags the future lead feature as unavailable at prediction time.
Test period: 1957-09-01 to 1960-12-01
Chronological test MAE after removing future feature: 19.1 passengers
Conclusion: the original holdout score depended on information unavailable at prediction time.
```

How the skill helped: it did not stop at "chronological split exists." It checked the feature contract and caught future information in the model inputs.

## Case 3: Future Backfill In Weather Imputation

Dataset: Seattle daily weather from Vega datasets.

Task: forecast tomorrow's max temperature from prior weather readings.

### Without The Skill

Command:

```bash
python examples/case_03_forward_fill_weather/without_skill.py
```

Observed output:

```text
WITHOUT SKILL LOOP
Dataset: Seattle daily weather
Task: forecast tomorrow's max temperature
Test period: 2015-01-01 to 2015-12-30
MAE with future backfill imputation: 2.77 C
One-shot conclusion: imputation is just a harmless data-cleaning step.
```

The error is not the model or split. The issue is that backfill imputation can pull a future observation backward into the current row.

### With The Skill

Skill-guided review finding:

```text
Finding: future imputation.
Evidence: examples/case_03_forward_fill_weather/without_skill.py uses bfill() on a lag feature.
Why it matters: backfill can fill a missing value with a later observation that was unavailable at the prediction timestamp.
Fix: use past-only forward fill after chronological sorting, or fit imputation inside each training window.
```

Corrected command:

```bash
python examples/case_03_forward_fill_weather/with_skill.py
```

Observed output:

```text
WITH SKILL LOOP
Audit response: checklist flags future backfill as a high-severity imputation risk.
Test period: 2015-01-01 to 2015-12-30
MAE with past-only forward fill: 2.77 C
Conclusion: use point-in-time-safe imputation and rerun before trusting the score.
```

How the skill helped: it caught a logic violation even though the small demo metric happened to stay the same after correction. That is the point of a failable audit check: it blocks invalid evaluation logic before relying on performance deltas.
