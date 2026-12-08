# Model Card: Capstone Black-Box Optimisation Approach

Dec 8, 2026

## Overview

- **Name:** Adaptive Trust-Region GP-EI Pipeline.
- **Type:** sequential, surrogate-based Bayesian optimisation for expensive black-box functions, with one query per function per round. It is a procedure built from existing parts (Gaussian process, expected improvement, trust regions), not a trained model.
- **Version:** v1.0, the Week 10 build. It is the tenth iteration of the pipeline. Week 10 results were not available when this card was written.
- **Author:** repository owner.
- **Companion document:** the dataset datasheet, which describes the 247 points the approach produced and used.

## Intended use

The approach suits problems where each evaluation is costly, the function has no usable formula or gradient, and the budget is a few dozen queries.

**Suitable**

- Low to moderate dimension (2 to 8 inputs) with inputs scaled to \[0, 1\].
- Scored on the best value seen, not on average performance, which is why expected improvement with ξ = 0 fits.
- Roughly smooth functions, where a local model near the best point is informative.
- Teaching and auditing: it is easy to inspect why each query was chosen.

**Avoid**

- Finding a guaranteed global optimum. The search is local and exploitative by design.
- Safety-critical or irreversible real-world settings, where a bad query has a cost the pipeline does not model.
- Batch or parallel evaluation (it proposes one point per function per round), discrete or categorical inputs, and constraints.
- Functions with sharp discontinuities or very high dimension, where a stationary GP is a poor fit.

## Details

Each round, for each function, the pipeline fits a surrogate to all readings so far, proposes the point it expects to improve most, and I submit it. The approach changed in response to what each week showed.

**Core components**

- **Surrogate:** a scikit-learn Gaussian process with an ARD kernel (Matern 3/2, Matern 5/2 or RBF, chosen by log marginal likelihood), `normalize_y=True` and 30 optimiser restarts.
- **Noise:** a per-function noise floor, set in Week 8 by likelihood test: 1e-6 for F4, 1e-4 for F5, F7 and F8, and 0.03 for F2, F3 and F6.
- **Acquisition:** expected improvement against the best raw reading.
- **Trust regions:** a box around the best point, from ±0.015 (F4) to ±0.25 (F5), growing after an improvement and shrinking after a miss.
- **Cross-checks:** five proposal methods (GP, TPE, random forest, TuRBO, trend) combined by a consensus medoid, with leave-one-out Spearman reliability and z-score calibration against stored predictions.
- **Transforms:** log for F5, signed log for F1, plus a log-quadratic peak fit for F1.

**How it evolved**

1. **Weeks 1 to 4, explore and learn.** Broader searches, an early version of the pipeline, and calibration checks that showed the surrogate's uncertainty was usable (typical miss about 1 sd from Week 4).
2. **Weeks 5 to 6, correct by hand.** I overrode the pipeline for F2 and F3 in Week 5 and began holding well-placed inputs fixed.
3. **Week 7, match the scoring rule.** An external review prompted me to test its claims against the code. I then set ξ = 0 and judged candidates by the best raw reading, since I am scored on the best observed value.
4. **Week 8, noise by function.** F4 repeated an earlier reading exactly, so I tested each function for noise and gave each its own floor. Two bugs were fixed: a display error in the best estimate, and anchoring that undid held inputs.
5. **Weeks 9 and 10, exploit and hold.** Trust regions were tuned per function, F1 moved to a log-quadratic peak, and F2, F3 and F7 kept held inputs. Week 10 queries were submitted with the same configuration.

## Performance

The main metric is the best observed reading per function, because that is how the capstone is scored. Results after Week 9 (Week 10 pending):

| Function | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | Best so far |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 (2D) | -0.006138 | 1.18e-13 | 1.47e-288 | 4.89e-144 | 3.62e-23 | 3.29e-23 | 6.56e-12 | 1.363e-11 | 2.193e-11 | 2.2e-11 |
| F2 (2D) | -0.02570 | 0.5927 | 0.4498 | 0.5064 | 0.02115 | 0.6410 | 0.6018 | 0.4725 | 0.6582 | 0.658 |
| F3 (3D) | -0.1384 | -0.04759 | -0.02077 | -0.03520 | -0.02577 | -0.05733 | -0.0333 | -0.02114 | -0.01947 | -0.0195 |
| F4 (4D) | -0.3788 | 0.7121 | 0.4941 | 0.5877 | 0.2112 | 0.1057 | 0.7121 | 0.4687 | 0.5043 | 0.712 |
| F5 (4D) | 1638.9 | 2605.3 | 4268.9 | 4584.9 | 5074.2 | 6947.4 | 8662 | 5652 | 6467.6 | 8662 |
| F6 (5D) | -0.4625 | -0.5168 | -0.8708 | -0.6131 | -0.6068 | -0.6097 | -0.2571 | -0.2969 | -0.4738 | -0.257 |
| F7 (6D) | 1.2188 | 1.4622 | 1.6873 | 1.5404 | 1.6187 | 1.7345 | 1.6802 | 1.8394 | 1.9283 | 1.928 |
| F8 (8D) | 9.8909 | 9.8588 | 9.8486 | 9.8261 | 9.7337 | 9.8561 | 9.8654 | 9.9314 | 9.9720 | 9.972 |

- **Improvements:** 27 of the 72 weekly queries beat the best reading at the time. F1, F2, F3, F7 and F8 set their best in Week 9. F4 set its best in Week 2 (reproduced exactly in Week 7), and F5 and F6 in Week 7, so all three have stalled for at least two rounds.
- **Supporting metrics:** calibration of predictions against outcomes (z-score; typical miss about 1 sd since Week 4), and leave-one-out Spearman rank correlation as a reliability check for each surrogate. Neither is a score, only a check on whether to trust the model.
- **What these numbers cannot show:** whether any best is near the true maximum. Without a reference optimum or repeated runs, I can report progress, not optimality. The best readings for F2, F3 and F6 are also inflated by noise (winner's curse).

## Assumptions and limitations

**Assumptions**

- Each function is smooth and roughly stationary, so a GP with one length scale per input describes it.
- Noise is constant within a function and either near zero (F4, F5, F7, F8) or modest (F2, F3, F6), as estimated by likelihood test.
- The best region found so far is worth refining. This is why trust regions stay close to the incumbent.
- Held inputs (F2, F3, F7) are assumed to be at good values and can stay fixed.
- The score is the best single reading, so over-exploiting is acceptable.

**Constraints and failure modes**

- **Local traps:** with trust regions and ξ = 0, the search can settle in a local peak and never look elsewhere. F4, F5 and F6 stalling after Week 7 is consistent with this.
- **Thin coverage:** F8 has 49 points in 8 dimensions, so large regions are unobserved and the GP's uncertainty there is a guess.
- **Wide output ranges:** F1 (about 1e-288 to 2e-11) and F4 (sd about 9) strain a stationary GP, even with transforms.
- **Winner's curse:** with noisy functions, the best reading overstates the true value, and the pipeline then chases it.
- **Fragility and evidence:** held inputs were never re-explored, a code path once undid them (fixed in Week 8), and the five-method consensus has no ablation showing it beats the plain GP.
- **Single run:** one seed, one budget, no repeats. Results are anecdotal, and seeds and package versions are not pinned.

## Ethical considerations

Transparency is what lets someone else check, reproduce and adapt this work, and the main risk here is overclaiming.

- **Reproducibility:** the notebook holds the full history, configuration and code, so a reader can rerun any week. I should also pin package versions and record seeds, which I have not done. 
- **Honest reporting:** I state the scoring rule (best reading), the noise estimates and the winner's curse, so a high best value is not mistaken for a high true value. I also report the misses: F4, F5 and F6 stalled.
- **Disclosure of manual choices:** overrides, held inputs and the switch to ξ = 0 are recorded, not hidden, because they changed what was queried.
- **Real-world adaptation:** moving this to a real system (tuning a model, a process or a design) needs more than the code. Unmodelled costs, safety limits and constraints would have to be added, since wrong queries could cause harm.
- **Fairness and privacy:** no personal data and no people are affected in this exercise.

## Reflection

**How the approach makes decisions.** It trusts the surrogate near the best point. It asks where a reading above the current best is most likely, weighing predicted value against uncertainty, and restricts that search to a box around the incumbent. Held inputs and noise floors narrow the choice further. Where I override it, that is a human decision and is logged.

**Strengths**

- It targets the scoring rule directly (best reading), so exploitation is a feature.
- It is inspectable: kernel, noise floor and predicted versus observed values show why a point was chosen.
- It corrected itself. Calibration checks, the noise tests and the review of Week 7 each changed the design for the better.

**Limitations**

- It is local, so it may miss better regions, and F4, F5 and F6 hint at that.
- Its confidence rests on assumptions I could test only partly. Calibration is good in aggregate, but the data are few.
- Without repeats or ablations, I cannot say which components helped. Some gains may be luck.

**Would more detail improve the card?** A little, in two places: pinned versions and seeds (so it can be rerun) and a short ablation of the consensus step against the plain GP. I would not add more elsewhere. The six required sections already cover use, method, results, limits and ethics, and the details that matter (noise, trust regions, held inputs) are named once. Extra pages of per-week parameters would bury the decisions a reader needs, and the notebook already holds them.
