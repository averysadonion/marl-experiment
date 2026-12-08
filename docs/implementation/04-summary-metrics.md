# 04 · Report metrics in `study/summarize.py`

Extend the existing summarizer so one invocation produces the numbers needed for the report figures and tables. Implement the calculations in `study/summarize.py`, with regression tests in `tests/test_evaluation.py`. The user will make the figures. A plotting script should only have to select fields, order rows, convert fractions to percentages or steps to thousands, and draw.

## 1. Output contract

Keep the current CLI, Python entry points, output keys and values compatible. Add a `post_production` section to the returned dictionary and JSON. The existing 24/32 two-checkpoint endpoint and each seed’s final-five mean and range retain their original protocol status. Mark the new definitions as post-production. Reuse the complete checkpoint rows, pickup counts, adjacency helper, normalized AUC helper and censored median already in the module. Read the evaluation rows once.

Expose three plot-ready collections. Flat records with named fields are sufficient.

| Collection | One record per | Contents |
|---|---|---|
| `seed_thresholds` | method × training seed × cutoff | Event steps, confirmation steps, persistence counts, denominators, rates and eligibility |
| `method_thresholds` | method × cutoff | Median step for each event, reached/total seeds, follow-up means and contributing seed counts |
| `paired_thresholds` | cutoff × event definition | Matched IQL and IQL-FP values and differences by seed, counts by outcome, median paired difference and difference of method medians |

Include the threshold numerator and layout denominator, budget, interval, rule lengths, units and difference direction in the output or its metadata. Export integer joint training steps and unrounded fractions. Use JSON `null` for unavailable values and indicate why. Preserve a genuine zero step or zero rate. Include all four methods where present and support single-method input. Keep the 24–32 layout sweep specific to evaluations with 32 layouts and mark it inapplicable for other sizes.

## 2. Acquisition and persistence

For each training seed and **every integer cutoff from 24 through 32 inclusive**, a scheduled checkpoint qualifies when at least that many of its 32 complete layout episodes have a nonempty `pickup_steps`. A layout counts once even if both foods were collected. Include step 0. Use the run’s configured interval and budget.

| Per-seed field | Calculation |
|---|---|
| First single hit | Earliest qualifying checkpoint. |
| First pair and first five | For each streak length, save the first step of the earliest qualifying streak and the step that confirms it. Credit the start. Require consecutive scheduled checkpoints. |
| Uninterrupted through budget | Start of the final qualifying streak ending at the actual budget checkpoint. Require at least two adjacent qualifying checkpoints. A lone hit at the budget does not qualify. |
| All later checkpoints after first hit | Strictly after the first single hit, count qualifying checkpoints and total complete follow-up checkpoints through budget. Save hits, denominator and fraction. A dip followed by a recovery counts as a miss and a later hit. |
| All later checkpoints after confirmation | Same calculation, starting strictly after the **second** checkpoint of the first pair. Also save whether the seed had no later dip, with at least one later observation and full follow-up coverage required for a positive finding. |
| Next ten after confirmation | Count hits at precisely the next ten scheduled checkpoints after the confirming pair. Export hits, denominator and fraction for eligible seeds. All ten must exist within budget and be complete. |
| Final five at each cutoff | Count how many of the final five scheduled checkpoints through budget qualify. Export hits, denominator and fraction. Require all five regardless of first-hit date. |

Use the existing completeness checks on episode count and unique layouts. A gap breaks a streak. Distinguish an unobserved event on a complete run from insufficient coverage on a partial run. Never silently substitute an earlier checkpoint for the budget. For variable-length follow-up, expose observed and expected checkpoint counts. With no follow-up, the denominator is zero and the fraction is null. Keep fixed-window eligibility explicit.

## 3. Aggregates and matched comparisons

- For each event and cutoff, export method median time, number reaching it, total seeds and the number with incomplete coverage. On complete runs use the existing censored median, ranking unreached seeds after observed times. Two of five qualifying produces a null method median. Flag partial coverage separately so an unfinished run cannot be interpreted as a completed failure.
- For each follow-up window, export the arithmetic mean of eligible seeds’ fractions with equal seed weights, eligible seed count and total seed count. For no later dip, export seeds with no dip, seeds with a dip and eligible seeds. Retain the per-seed denominators so the report can display entries such as 75/76.
- Match `iql_fp` and `iql` by training seed at each cutoff for each event. Use **IQL-FP minus IQL** throughout. Emit both step values, their signed difference when both are observed, counts earlier for each method, tied, only one reached, neither reached and missing/incomplete. Give the median within-seed difference among doubly observed pairs with its denominator. Also emit the signed difference of the two censored method medians when both exist. The comparison panel needs the latter. A censored pair has no numerical difference.
- To reproduce the reported within-seed reversals, also count matched seeds at each cutoff with IQL earlier on the first pair and IQL-FP earlier on the uninterrupted rule, and vice versa. Give the number with all four times observed and treat ties separately.

## 4. Other post-production calculations used in the analysis

| Output | Calculation |
|---|---|
| Late pickup level and fluctuation by method | Across seeds with the complete final five scheduled checkpoints, average the existing per-seed mean pickup rates. Separately average each seed’s existing max-minus-min range in percentage points. Save both means and contributing seed count. |
| Reliable full clear | At every complete checkpoint count layouts with `food_remaining == 0`. Export per-seed counts and rates, and the equal-seed mean rate at each step. Apply the 24/32 two-checkpoint rule to that series and export seed steps, method censored medians, reached/total and the matched IQL comparison. At budget export exact pickup and full-clear episode numerators and denominators per seed and method for count labels. |
| Early pickup AUC | From step 0 through the configured end of epsilon annealing (200,000 steps in production), integrate each seed’s pickup-rate curve using trapezoids and divide by that window’s duration. Require the complete window. Export window bounds, per-seed values, equal-seed method means and contributing counts. |

If the scripted-policy comparison is included, accept its existing episode-record JSON as an optional explicit input. From `episode_data`, count episodes, episodes with a pickup, episodes with two pickups, full clears relative to `food_spawned`, and first pickups by episode step 10. Export counts and rates by policy in a separate diagnostic section. Repeats and layouts are the observation units here. The production run directory alone should still generate all training and persistence measures.

## 5. Acceptance

1. Run the usual CLI against saved evaluations, writing to a fresh output path, for example `python -m study.summarize runs/production --output /tmp/marl-report-summary.json`. Compare every pre-existing field to the frozen production JSON. New fields must also be available to callers of `summarize_rows` and `summarize_directory` for their supplied data.
2. Use small synthetic cases to test exact threshold equality, step-zero credit, a gap or duplicate-layout checkpoint breaking a streak, dip then recovery, a lone final hit, missing budget, zero and fewer than ten later checkpoints, unequal follow-up lengths, missing seed pairs and censoring. A pair confirmed at 300k must use 310k–400k inclusive for its ten-checkpoint follow-up on the production schedule.
3. Use these existing production results as integration checks. Compute them from the records. Values below are ordered **IQL, IQL-FP**.

| Check | Expected |
|---|---|
| 24/32 median first pair | 320k, 300k |
| 24/32 median first five | 340k, 300k. The median paired FP-minus-IQL difference is zero. |
| 24/32 median uninterrupted start | 360k, 360k |
| 24/32 mean fraction over next ten | 0.96, 0.80, with five eligible seeds each |
| 29/32 median first pair / first five / uninterrupted | IQL 420k / 470k / 740k. IQL-FP 450k / 590k / 620k. |
| 32/32 first five | Both methods reached on two of five seeds. Both medians are null. |
| 24/32 median reliable full clear | 450k, 590k |
| Final pickup and full-clear counts | IQL 156/160 and 148/160. IQL-FP 154/160 and 151/160. |
| Early normalized AUC | Approximately 0.1444, 0.1344 |

4. Verify that selecting fields from the resulting JSON suffices to draw the two-checkpoint, five-checkpoint and uninterrupted curves together, the difference between method medians, matched-seed plots, and the retention tables including their denominators. In the implementation handback, list the exact JSON paths for those figures and the CLI command that generates them.
