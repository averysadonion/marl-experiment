# MARL project roadmap through December 8, 2026

The group will compare **deep IQL, IQL with replay fingerprints, VDN, and QMIX** on one restricted-visibility, forced-cooperation LBF task. The main outcome is training steps to reliable joint pickup. The [project proposal](MARL_LBF_Project_Proposal.md) defines the event, evaluation schedule, and all metrics.

## Ownership

| Member | Method and reading | Shared responsibility |
|---|---|---|
| **You** | Both IQL variants. Read Tan for independent learning, Mnih for deep Q-learning, and Foerster for fingerprints. | Verify replay uses the collection-time fingerprint and that evaluation uses the checkpoint’s training-stage features. Lead the introduction and assemble the report. |
| **Johann** | VDN. Read Sunehag and the evaluation guidance in Agarwal. | Own the evaluation episode log, plots, and seed-level summaries. Check the pickup counter, return aggregation, and timeout handling. |
| **Adam** | QMIX. Read Rashid, with Weighted QMIX and QTRAN for interpretation. | Own the shared configuration and run manifest. Verify that all four resolved configurations enable the GRU at the same hidden width. Check exploration schedules and mixer inputs. Lead Methods integration. |

All three read the LBF and evaluation portions of Papoudakis. Each member writes their method subsection and helps interpret the four-way comparison.

## Research and pilot handoff · November 24–29

| Date | Work and output |
|---|---|
| **Nov 24–27** | The original reading window covered IQL, VDN, and QMIX. Carry the method notes and LBF environment setup into the revised comparison. |
| **Nov 28–29** | Bring together the literature notes. Add the fingerprint hypothesis and implementation details. Agree on the proposed one-setting experiment and checkpoint definitions. Identify any remaining setup work for Monday’s pilot. |

## Experiment and analysis · November 30–December 6

Plan for **1,000,000 joint training steps per seed** across all four methods. Use separate pilot training seeds and evaluation layouts, with 32 greedy episodes every 10,000 steps.

- **200,000-step pilot review.** Check the joint-pickup curves and episode logs for each method. Use measured throughput, including evaluations, to estimate the time for the main runs.
- **500,000-step budget decision.** Use a common **500,000-step** budget if every pilot seed for every method records a joint pickup in at least **24 of 32 episodes** at both **490,000 and 500,000 steps**. Otherwise, keep **1,000,000 steps per seed**. Record the decision in the run manifest before launch. Use the fixed 1,000,000-step fingerprint denominator and the same exploration schedule in absolute steps for either budget.

| Date | Work and output |
|---|---|
| **Mon, Nov 30** | Start the pilot for all four methods. Check replayed fingerprints, one true joint pickup, a no-pickup timeout, and reward aggregation. Match explicit network and exploration settings. Apply the pilot budget decision, then freeze the seed lists, threshold, and author assignments. Launch **4 methods × 5 training seeds = 20 runs** after the budget is set. |
| **Tue–Wed, Dec 1–2** | Evaluate at step zero and every 10,000 training steps, using the same 32 held-out episodes per checkpoint. Inspect a sample episode row from each method. Confirm missed pickups and timeouts remain in the data. Check the run manifest and remaining compute time. Draft the introduction, related work, and methods. |
| **Thu–Fri, Dec 3–4** | Finish the runs and final evaluations. Johann produces the pickup and return curves. Adam checks that the peak-return checkpoint is shared across seeds within each method. You prepare the matched-seed fingerprint comparison. Produce the first results table and final-episode timing summaries. |
| **Sat, Dec 5** | Freeze the results. Compare time to reliable pickup and normalized area across all four methods. Report how many seeds reached the threshold. Use final full clears, within-episode timing, late stability, and peak, average, and final return to interpret the curves. |
| **Sun, Dec 6** | Merge the results into one account of what the agents learned and how quickly. Write the conclusion and abstract, then check the complete IEEE report against the marking scheme. |

If the pilot shows that five seeds per method exceed available compute, use **three per method (12 runs)** and document the change before the main runs. Retain a balanced comparison. Include valid low-performing seeds in the results. If the threshold remains out of reach, report attainment counts and use the prespecified area under the pickup curve to compare progress.

## Submission · December 7–8

| Date | Work and output |
|---|---|
| **Mon, Dec 7** | You review VDN, Johann reviews QMIX, and Adam reviews both IQL variants. Verify figures against the episode logs, resolve citations, and export the final report. |
| **Tue, Dec 8** | Check the exported PDF, author details, and official course cutoff. One group member submits and another verifies the receipt. |
