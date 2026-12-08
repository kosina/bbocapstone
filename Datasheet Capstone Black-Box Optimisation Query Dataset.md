# Datasheet: Capstone Black-Box Optimisation Query Dataset

Dec 8, 2026

## Summary

This dataset holds 247 query and result pairs from my ten-week black-box optimisation capstone: eight unknown functions with 2 to 8 inputs each, 175 initial points supplied with the task plus 72 weekly queries I chose (Weeks 1 to 9). Version 1.0 does not yet include Week 10 results. Every point after the initial set was chosen adaptively to look for a maximum, so the data suit auditing and teaching, not benchmarking.

## Motivation

I created this dataset as the full record of my search for the maximum of eight unknown functions, so that my strategy can be reviewed, reproduced and criticised. The task is sequential optimisation under a tiny budget: one query per function per week for 13 weeks, with no access to the functions' formulas.

- **Task supported:** auditing a small-budget Bayesian optimisation run, and teaching how surrogate models, noise estimates and acquisition rules behave on real, imperfect data.
- **Who created it:** me, as coursework for a professional certificate in machine learning and AI.
- **Funding:** none.
- **Gap it fills:** none. It is not a public benchmark and was never designed as one.

## Composition

Each instance is one query to one function: a vector of inputs and the single number the function returned. There are eight functions, so the data are eight small, separate tables, not one pooled table.

| Function | Inputs | Initial points | Points after Week 9 | Best reading so far |
| --- | --- | --- | --- | --- |
| F1 | 2 | 10 | 19 | 2.2e-11 |
| F2 | 2 | 10 | 19 | 0.658 |
| F3 | 3 | 15 | 24 | -0.0195 |
| F4 | 4 | 30 | 39 | 0.712 |
| F5 | 4 | 20 | 29 | 8662 |
| F6 | 5 | 20 | 29 | -0.257 |
| F7 | 6 | 30 | 39 | 1.928 |
| F8 | 8 | 40 | 49 | 9.972 |
| Total |  | 175 | 247 |  |

- **Format:** inputs are six-decimal values in \[0, 1), written as hyphen-joined strings. Outputs are floats. Values are capped at 0.999999 at the upper boundary.
- **Ranges differ widely.** F1 readings span roughly 1e-288 to 2e-11, F4 from about -33 to 0.712, F5 up to 8662. This is why I model F1 and F5 on a log scale.
- **Noise differs by function.** I estimated F2 at about ±0.08, F3 about ±0.007 and F6 about ±0.1. F4, F5, F7 and F8 look noise-free by likelihood test, and F4 reproduced an earlier reading exactly.
- **Missing and unusual inputs:** some inputs were held fixed across weeks (F2, F3 and F7) once they looked well placed, so those dimensions are barely explored. Some queries repeat an earlier input.
- **Provenance gaps:** I did not generate the 175 initial points; they came with the task, and I do not know how they were drawn.
- **Splits and labels:** none. There is no train or test split, and the "label" is the function value itself.
- **Personal data:** none. No people, no sensitive attributes, no confidential material.

## Collection process

I collected the data by submitting one query per function each week for ten weeks. Each result came back as a single number, and I appended it to the notebook's history.
- **How queries were chosen:** a Python pipeline in my notebook proposed each query. It fits a Gaussian process surrogate to the history, then picks the point with the highest expected improvement inside a trust region around the best reading. Five proposal methods (GP, TPE, random forest, TuRBO and a trend method) were compared and a consensus point used.
- **How the strategy changed:** early weeks explored more. From Week 7 I set the exploration parameter to zero and scored on the best observed reading. Week 8 added a per-function noise floor, and held inputs were introduced for F2, F3 and F7. Trust regions run from ±0.015 (F4) to ±0.25 (F5), and shrink after a miss.
- **Manual overrides:** I overrode the pipeline in some weeks (for example F2 and F3 in Week 5) and recorded this in the notebook.
- **Sampling is not random.** Because every query was chosen using earlier results, the points cluster near each function's best region. Treating them as independent samples would be wrong.
- **Outcome:** 27 of the 72 weekly queries improved a function's best reading.
- **Ethics:** no human subjects, no personal data and no deception.

## Preprocessing and uses

The stored data are raw: every reading is kept exactly as returned, in the notebook's history. All transformations happen inside the modelling step and are never written back.

- **Transforms for modelling only:** log for F5, and a signed log for F1 (sign(y)·max(log10|y| + 300, 0)) because its readings span hundreds of orders of magnitude. I also fit a log-quadratic peak model to F1. Other functions are modelled on the raw scale, standardised inside the GP.
- **Tried and dropped:** clipping F4's extreme negative readings. It hid real structure, so I kept all values.
- **No cleaning, deduplication or relabelling.** Repeated inputs are kept because they are how I measured noise.

**Appropriate uses**

- Replicating or auditing my pipeline, and checking its calibration claims.
- Teaching Bayesian optimisation, noise estimation and the winner's curse on a small, imperfect case.
- Studying how a local, trust-region search behaves with 20 to 50 points.

**Inappropriate uses**

- Claiming any reported maximum is the global one. Coverage is thin, especially in 8 dimensions, and the held inputs were never re-explored.
- Treating the values as real-world measurements or training a predictor for real tasks.
- Comparing optimisation methods from this single adaptive run. One seed, one budget and exploitation-heavy sampling cannot support that.

**Assumptions and biases to keep in mind**

- The surrogate assumes smooth, stationary functions. F1's near-zero plateau and F4's wide range strain this.
- The best reading is biased upward by noise (winner's curse), mainly for F2, F3 and F6.
- Selection bias: points sit where I believed the maximum was, so the data overstate how good a typical point is.

## Distribution and maintenance

The dataset lives in my capstone notebook (the history block) and its repository, with the README and figures. It is not published anywhere else.

- Maintainer: project author. Contact through the repository.
- **Versioning:** v1.0 is frozen after Week 10 results are added. Version 1.0 as written here covers Weeks 1 to 9 only. A changelog will record each change.
- **Corrections:** errors, such as a mistyped reading or a rounded value, are fixed in a new minor version through repository issues, never by silently editing history.
- **Known limits of the record:** my notebook is the source of truth. There is no pinned requirements file and the random seeds are undocumented, so exact re-runs may differ in the sixth decimal.
- **Retention:** no plan to extend the dataset after the course ends.
