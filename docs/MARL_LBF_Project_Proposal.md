# How quickly do agents learn to cooperate in Level-Based Foraging?

## Research question, hypothesis, and objectives

How many training interactions do **baseline deep Independent Q-Learning (IQL), IQL with replay fingerprints, Value-Decomposition Networks (VDN), and QMIX** need to learn a reliable joint pickup? Once trained, how early in an episode do their agents make that pickup?

**Hypothesis.** In the two-agent, reduced-sight, forced-cooperation LBF task, fingerprinted IQL (IQL+FP) will reach reliable joint pickup in fewer training steps than baseline deep IQL. The primary criterion is at least one joint pickup on at least **24 of 32 held-out layouts at each of two consecutive checkpoints**. We credit the first checkpoint once the second confirms it.

- **O1 — Learning speed.** Measure the training steps each IQL variant requires to reach reliable joint pickup and compare the methods across five matched training seeds.
- **O2 — Comparison with VDN and QMIX.** Compare the learning speed and final pickup performance of IQL and IQL+FP with those of VDN and QMIX under the same environment configuration and training budget.
- **O3 — Persistence.** Assess how consistently IQL and IQL+FP maintain the pickup criterion after first reaching it and how much their pickup rates fluctuate near the end of training.

Old experiences can be harder to interpret when teammates have changed their behavior. A fingerprint gives the Q-network clues about how the teammates acted when each experience was recorded. VDN and QMIX give two reference points for what a team can achieve by learning a joint action value.

Foerster et al. tested fingerprints in StarCraft. Papoudakis et al. benchmarked IQL, VDN, and QMIX in LBF and reported maximum and average evaluation returns. Our extension combines a controlled fingerprint comparison with a direct measure of when cooperation emerges in LBF. The course connection is function approximation, temporal-difference learning, and the effects of inputs and network structure on sample efficiency. [Foerster et al.](https://proceedings.mlr.press/v70/foerster17b.html) · [Papoudakis et al., §4.4](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/a8baa56554f96369ab93e4f3bb068c22-Paper-round1.pdf)

## Four methods, one task

| Method | What changes in learning |
|---|---|
| **Baseline deep IQL** | Each agent estimates action values from its local observation history using a gated recurrent unit (GRU), episode replay, a target network, and the shared team reward. The agents share weights and each maintains its own memory. |
| **IQL with fingerprints** | Use the same IQL learner. Two extra inputs give the fraction of the planned 1,000,000-step horizon elapsed and the exploration probability ε when the experience was collected. Store them with the experience and reuse the recorded values in replay, including the corresponding next observation for the target. During greedy evaluation, supply the checkpoint’s training-stage fingerprint and turn off random action selection. |
| **VDN** | Train on the summed agent values, so each agent’s estimate contributes additively to the team value. |
| **QMIX** | Train a state-conditioned network that combines agent values monotonically. In the pinned EPyMARL LBF wrapper, the mixer’s state is the two agents’ observations concatenated. Each agent still chooses its action locally. |

Use one **8 × 8 forced-cooperation** LBF setting with **two agents, up to two foods, sight radius 2, and a 50-step limit**. Both agents must be beside the same food and choose the load action on the same step. Count a pickup when the food disappears. Sum the two environment rewards once to form the common team reward. [LBF implementation](https://github.com/uoe-agents/lb-foraging) · [EPyMARL](https://github.com/uoe-agents/epymarl)

Plan **four methods × five matched training seeds = 20 runs**. Use a parameter-shared GRU of the same hidden width for all four methods. With sight radius 2, memory can help an agent track where it last saw its partner. Papoudakis et al. selected GRUs for parameter-shared IQL, VDN, and QMIX in LBF. Foerster et al. observed smaller fingerprint gains with recurrent agents in StarCraft, so the question here is whether explicit training-stage information adds value beyond observation history in LBF. [Papoudakis et al., Appendix I, Tables 12, 26, and 28](https://arxiv.org/html/2006.07869) · [Foerster et al., §6.2](https://proceedings.mlr.press/v70/foerster17b/foerster17b.pdf)

Explicitly enable recurrence for every method. Match the optimizer learning rate, exploration schedule, replay settings, and training-step budget. The original plan also matched target updates across methods. The amendment below records the settings for the reference methods. Reset each agent’s hidden state at every episode start and replay each sampled episode in time order with its recorded inputs.

### Protocol amendment · December 5, 2026

The primary comparison isolates the effect of adding replay fingerprints. IQL and fingerprinted IQL both inherit the shared training settings, including a learning rate of 0.0005 and a hard target-network copy every 200 learner updates. For the VDN and QMIX reference methods, pilot data can inform the target-update rule. All four methods use the same evaluation schedule, held-out layouts within each phase, and cooperation criterion. [Experiment configuration](../configs/experiment.toml)

**QMIX decision.** Use soft target updates with τ = 0.01 at each learner update and a learning rate of 0.0005. We compared hard and soft updates over 500,000 joint training steps on the same three pilot seeds. Each pair used identical starting weights and the same 32 evaluation layouts. The table records the first of two consecutive checkpoints with a pickup in at least 24 of 32 games.

| Pilot seed | Hard updates every 200 learner updates | Soft updates with τ = 0.01 |
|---|---|---|
| 901 | Unreached by 500k | 460k, confirmed at 470k |
| 902 | Unreached by 500k | 470k, confirmed at 480k |
| 903 | Unreached by 500k | Unreached by 500k |

Soft updates met the criterion on two of three seeds, while hard updates met it on zero. Seed 903 also had a lower pickup rate averaged over training with soft updates, so the benefit varied by seed. Papoudakis et al. also selected soft updates for parameter-shared QMIX on LBF, at a learning rate of 0.0003. [Papoudakis et al., Appendix I, Table 28](https://arxiv.org/html/2006.07869#A9.T28)

**VDN selection rule.** The current default is a hard copy every 200 learner updates. Compare it with τ = 0.01 on pilot seeds 901–903, using 0.0005 learning rate, 500,000 training steps, and the same evaluator in both conditions. Select the setting with more seeds reaching reliable cooperation by 500k. If the counts tie, choose the higher mean normalized pickup AUC across the three seeds. If both measures tie, retain hard updates. Record the selected setting and freeze the configuration before running the matched production seeds. Report the target-update diagnostics as pilot evidence.

## Training budget and pilot

Plan for **1,000,000 joint training steps per seed** for all four methods. Run the pilot on training seeds and evaluation layouts reserved for the pilot. Use the same 10,000-step evaluation schedule and 32 greedy episodes per checkpoint. At **200,000 steps**, review each method’s joint-pickup curve, check the episode logs, and project total runtime for the main runs.

At **500,000 steps**, choose a common **500,000-step** budget if every pilot seed for every method records a joint pickup in at least **24 of 32 episodes** at both the **490,000- and 500,000-step checkpoints**. Otherwise, retain the **1,000,000-step** budget. Use the fixed 1,000,000-step denominator for the training-stage fingerprint and specify the shared exploration schedule in absolute training steps for either stopping point. Record the selected budget and freeze the setup before starting the main runs on the matched production seeds.

## Evaluation measures specified before production

One **training step** is one joint interaction with LBF. Evaluation steps are counted separately. Evaluate the untrained policy, then every **10,000 training steps** through the common final budget. At each checkpoint, run **32 greedy episodes** on the same held-out layout seeds for every method and training seed. Use separate layouts for the pilot.

**One row per evaluation episode** records method, training seed, training step, layout seed, episode length, initial food count, the step of each actual pickup, food remaining, and undiscounted team return. An empty pickup list is a valid observation. Record each run’s elapsed training time separately. Determine a full clear from the food remaining because the episode can also end at the time limit.

| Measure | Calculation and interpretation |
|---|---|
| **1. Training steps to reliable cooperation** | At every checkpoint and for each training seed, compute the percentage of the 32 episodes with **at least one joint pickup**. The proposed criterion is **75% (24/32) at two consecutive checkpoints**. Credit the first checkpoint once the second confirms it. Report each seed’s step count, how many seeds reached the criterion by the budget, and the median if at least half reached it. Label the others “unreached by budget.” |
| **2. Cooperation throughout training** | Plot that pickup percentage against training steps. For each seed, use trapezoids to calculate the area under the curve and divide by the training budget. The result ranges from 0 to 1 and reflects both how early cooperation emerges and how often it persists. It remains informative if few seeds reach 75%. |
| **3. Speed within a trained episode** | At the final checkpoint, report the percentage of **all** episodes with a first joint pickup by steps **10, 25, and 50**. An episode with zero pickups stays in the denominator at every step. This distinguishes fast coordination from occasional quick successes. |
| **4. Collection and full clears** | For every episode, divide foods collected by foods actually spawned. Also record whether every food was collected. Report the final mean fraction and full-clear percentage. A team that learns to collect the first food can still struggle with the second. |
| **5. Peak, average, and final team return** | Sum the original, undiscounted LBF team rewards within each episode. Average the 32 episode returns per training seed, then average seeds equally at each checkpoint. **Maximum evaluation return** is the highest of those checkpoint means. Record the earliest step attaining it. **Average return** is the mean of the checkpoint means across training. **Final return** is the mean at the last checkpoint. Save the largest single-episode return as a separate diagnostic. [Papoudakis et al., §4.4](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/a8baa56554f96369ab93e4f3bb068c22-Paper-round1.pdf) |
| **6. Late stability** | For each seed, report the mean joint-pickup percentage over the final five checkpoints and its range in percentage points. Use the mean to describe the level achieved and the range to describe how much it fluctuated. This describes stability within the observed budget. |

In this LBF configuration, foods in an episode have equal value, rewards are normalized, and failed loads have zero penalty. Team return therefore equals the fraction collected. Keep both for benchmark comparability and an instrumentation check. A seeded check with sampled actions collected one of two foods at step 24. Adding four idle steps moved that pickup to step 28 and left return at 0.50 in both episodes.

**Analysis.** Show individual training seeds on the joint-pickup curves and summarize them by method. For the main hypothesis, compare threshold attainment and the difference in normalized area between the two IQL variants on matched seeds. Show VDN and QMIX on the same axes. A second plot of mean return and a small table of peak, average, and final performance will show whether early gains last. A single high checkpoint can reflect evaluation noise. The independent replications are the training seeds. Similar peaks can coexist with different learning speeds, and a stable low success rate is a possible outcome. [Agarwal et al.](https://arxiv.org/abs/2108.13264)

### Post-production analysis amendment · December 7, 2026

We formalized persistence as O3 after the production runs were complete. The original plan already specified the **mean and range of each seed’s pickup rate over the final five checkpoints** (measure 6, steps 960k–1M). These describe late performance. To measure what happened immediately after the agents first met the primary criterion, we added the follow-up analyses below using the saved evaluations.

| Measure added after production | Calculation and interpretation |
|---|---|
| **Maintenance after confirmation** | For each seed, count how many of the **next ten checkpoints** meet the same 24/32 cutoff after the first qualifying pair. Exclude the confirming pair. This gives each eligible seed the same 100k-step follow-up. Also report the fraction of all remaining checkpoints meeting the cutoff, starting separately after the first single hit and after the confirming pair, and how many seeds had no later dip after confirmation. |
| **Time to sustained joint pickup** | Credit the first checkpoint in the first run of **five consecutive** qualifying evaluations. The fifth confirms performance over 40k training steps. This measures the time to a sustained streak anywhere in training. |
| **Uninterrupted pickup through the budget** | Find the first checkpoint of the final qualifying streak that continues through 1M steps. Require at least two checkpoints in that streak. Its start can be identified only after training ends. |

**Threshold sensitivity.** Apply the two-checkpoint, five-checkpoint and uninterrupted-through-budget rules at every integer cutoff from **24/32 through 32/32**. At each cutoff, also summarize post-crossing follow-up rates and the fraction of the final five checkpoints meeting that cutoff. The original 24/32 two-checkpoint rule is the primary endpoint for the learning-speed hypothesis. Report the full sweep as a sensitivity analysis. Compute each measure per training seed, give eligible seeds equal weight for mean follow-up rates, and report the number contributing. A ten-checkpoint window requires ten later observations. For time-to-criterion medians, rank unreached seeds after observed crossings and report the median as unreached if fewer than three of five seeds qualify.

## Literature review and report outline

| Reading | Where it earns a citation |
|---|---|
| Tan on independent learners and Mnih et al. on DQN | **Background and Methods.** Trace the move from tabular action values to neural approximation, replay, and target networks. [Tan](https://web.mit.edu/16.412j/www/html/Advanced%20lectures/2004/Multi-AgentReinforcementLearningIndependentVersusCooperativeAgents.pdf) · [Mnih et al.](https://doi.org/10.1038/nature14236) |
| Foerster et al. on experience replay | **Background, Methods, and Discussion.** Explain why learning teammates make older transitions ambiguous, what the two fingerprint inputs encode, and how the LBF findings compare with StarCraft. [Foerster et al.](https://proceedings.mlr.press/v70/foerster17b.html) |
| Sunehag et al. on VDN and Rashid et al. on QMIX | **Background and Methods.** Explain additive and monotonic mixing, the team-level training target, and decentralized action selection. [VDN](https://arxiv.org/abs/1706.05296) · [QMIX](https://proceedings.mlr.press/v80/rashid18a.html) |
| Papoudakis et al. and Agarwal et al. | **Introduction, Methods, and Results.** Establish the LBF benchmark precedent, define comparable return summaries, and explain uncertainty across a small number of runs. [Benchmark](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/a8baa56554f96369ab93e4f3bb068c22-Abstract-round1.html) · [Evaluation with few runs](https://arxiv.org/abs/2108.13264) |
| QTRAN, Weighted QMIX, and COMA | **Related Work and Discussion.** Use the first two to discuss limits of factorization and COMA for an alternative approach to assigning credit for team outcomes. [QTRAN](https://proceedings.mlr.press/v97/son19a.html) · [Weighted QMIX](https://proceedings.neurips.cc/paper_files/paper/2020/hash/73a427badebe0e32caa2e1fc7530b7f3-Abstract.html) · [COMA](https://ojs.aaai.org/index.php/AAAI/article/view/11794) |

| Report section | What to include |
|---|---|
| **Abstract · 5** | State the task, four methods, primary measure, principal measured difference, and one limitation. Write last. |
| **Introduction · 10** | Motivate reliable joint action. State the learning-speed hypothesis and the objectives for acquisition, reference-method comparisons, and persistence. |
| **Background / Related Work · 20** | Connect deep Q-learning, replay nonstationarity and fingerprints, then explain joint value decomposition. Show what the earlier papers actually tested. |
| **Methods · 30** | Present the independent TD target, fingerprint inputs, VDN sum and QMIX monotonicity constraint. Define the joint-pickup event, threshold, evaluation schedule, seed handling, and controls. |
| **Results · 20** | Lead with the primary criterion and matched-seed curves. Report the reference methods, within-episode timing, full clears, returns, and planned late stability. Identify post-production persistence analyses when presenting O3. |
| **Conclusion / Future Work · 5** | Answer the fingerprint question and situate the result against VDN and QMIX. Limit conclusions to the tested task and budget. A second visibility range is a natural follow-up. |

The remaining **10 points** cover format and style. Use the IEEE conference template with consistent notation, readable figures, and author details. [Course marking scheme](</Users/hanigherwi/Downloads/marking scheme - Final Project Reports.pdf>) · [Course syllabus](</Users/hanigherwi/Downloads/Lecture 1.pdf>)
