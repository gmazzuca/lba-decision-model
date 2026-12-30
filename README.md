# Modeling fast decisions as a race

[![Tests](https://github.com/gmazzuca/lba-decision-model/actions/workflows/tests.yml/badge.svg)](https://github.com/gmazzuca/lba-decision-model/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Companion PDF](https://img.shields.io/badge/math-companion%20PDF-purple.svg)](docs/companion.pdf)

How do people choose between two options in under a second, and what changes when they are told to hurry?

This project fits **Linear Ballistic Accumulator (LBA)** race models to 23,848 human perceptual decisions, diagnoses the limits of a stimulus-blind baseline model, extends it, and tests the extensions on unseen sessions.

> **Engineering summary:** Vectorized closed-form NumPy/SciPy race likelihood, multi-start L-BFGS-B MLE with BLAS-capped multiprocessing, session-grouped anti-leakage cross-validation, SHA-256 dataset verification, and a typed, CI-tested Python package (`ruff`, `mypy`, `pytest`).

**In short**

- **Substantial out-of-sample gain.** On unseen sessions, the final model assigns observed choices and response times about **43% higher probability density (geometric mean)** than the pooled baseline (Model 1: `0.047` -> Model 5: `0.403`, delta = `+0.356`). Over the stimulus-dependent caution-only model (Model 4: `0.348`), the gain is `+0.055` (about 5.6% higher geometric-mean density per trial). Model 5 wins for all three participants in all 15 tests.
- **Joint choice and response-time predictions.** On choices alone, it matches logistic regression (`87.3%` accuracy, `-0.312` vs. `-0.318` answer log-likelihood per trial) while also predicting full response-time distributions.
- **Hurrying costs more than caution.** Under speed instructions, the scale-invariant drift-to-noise span shrinks for all three participants.

![Animation of two accumulators racing to a threshold, for an easy and a hard stimulus](figures/race.gif)

*Simulated with the fitted parameters of one participant. Evidence for each answer climbs at a random speed, and the first to reach the threshold decides the answer and the response time. The gray strip is time spent on seeing and pressing the key (`t0`). [MP4 version](figures/race.mp4)*

**Want the mathematics?** The [companion PDF](docs/companion.pdf) derives the model, the fitting, and the scoring step by step.

## The result

Three people judged whether squares of black and white pixels were "dark" or "light", with either speed or accuracy stressed. I compared five models plus a non-parametric check. Models 1 to 3 build progressively on the stimulus-blind `correct` baseline (pooled, per person, then with a uniform lapse mixture). Models 4 and 5 switch target from the hidden-source `correct` label to the observed `light` response, add brightness-dependent drift, and share `t0` and `p_guess` across instructions (which is why total parameter count drops from 36 to 33 between Models 3 and 4):

![Bar chart of held-out score for the five models](figures/model_comparison.png)

| Model (`results/*.csv` key) | Parameters | BIC (lower is better) | Score on unseen sessions (higher is better) |
|---|---:|---:|---:|
| 1. Original: one fit for everyone (`original`) | 10 | −2,596 | 0.047 |
| 2. Separate fit per person (`per person`) | 30 | −5,038 | 0.086 |
| 3. + occasional lapses (`+ lapses`) | 36 | −5,665 | 0.100 |
| 4. + drift depends on the stimulus (`+ stimulus`) | 33 | −17,788 | 0.348 |
| 5. + instructions change evidence too (`+ evidence`) | 42 | **−20,227** | **0.403** |
| Check: model 5 with a free drift per brightness bin (`free drifts`) | 90 | −19,275 | 0.391 |

The score is the average log-likelihood per trial. Only differences matter: `+0.356` between Models 5 and 1 means e<sup>0.356</sup> ≈ 1.43 times the geometric-mean probability density (about 43% higher), and `+0.055` between Models 5 and 4 means e<sup>0.055</sup> ≈ 1.056 (about 5.6% higher).

**Is the win consistent?** Leaving out two of each person's ten sessions at a time gives 15 tests. Model 5 scores higher than every other model in all 15 folds ([all scores](results/held_out_by_fold.csv)).

### Against a standard baseline

Logistic regression on brightness and instruction cannot predict response times, so this comparison uses answers only:

| Predicting the answer on unseen sessions | Correct | Log-likelihood per trial |
|---|---:|---:|
| Original model | 71.4% | −0.599 |
| Logistic regression | 87.3% | −0.318 |
| Final model | 87.3% | **−0.312** |

On choices alone, the two are about equal. The race model adds joint response-time distributions, and most parameters have a direct cognitive interpretation (with caveats on `t0` and cross-condition scaling below).

## Limits of the initial baseline model

The pooled baseline's aggregated response-time histograms looked reasonable, which hid two structural limits.

**It ignored the stimulus.** A nearly white square and a 50/50 square received the same predicted speed and accuracy, even though real answers depend strongly on brightness:

![Choices and response times against brightness, for data, original and final model](figures/choices_and_times.png)

**It predicted a noisy label.** The initial baseline modeled *correct* and *incorrect* answers. Because each square was drawn from one of two overlapping source distributions, `correct` only indicates whether the answer matched that hidden source. Even among the blackest squares, about 5% came from the "light" source. Models 4 and 5 predict the observed answer itself, dark or light.

![Response-time distributions for easy and hard stimuli](figures/rt_distributions.png)

## Modeling choices and literature conventions

**The S-curve in brightness.** In Models 4 and 5, the mean drift toward "light" follows a 4-parameter logistic curve in brightness: it changes fastest where squares are ambiguous and levels off where they look clearly black or white. This is my modeling choice, not part of canonical LBA. The authors of `rtdists`, for example, [fit these data](https://github.com/rtdists/rtdists/blob/master/vignettes/reanalysis_rr98.Rmd) with a separate drift for each of five brightness bins. As a check, I refitted Model 5 with a free drift for each of 11 bins (`free drifts`, 90 parameters). The free drifts trace nearly the same curve ([fitted values](results/parameters.csv)) and score slightly worse (`0.391`, BIC `−19,275`).

**Untruncated vs. truncated normal drifts.** Following `rtdists` with `posdrift=FALSE`, the race density in [`model.py`](src/lba/model.py) uses untruncated normal drifts conditioned jointly on at least one accumulator finishing (`1 - Phi(-v_w/s) Phi(-v_l/s)`). This differs from Brown & Heathcote (2008, Eq. 3, unnormalized) and from the default `rtdists` setting `posdrift=TRUE` (independent per-accumulator zero-truncation, Terry et al., 2015). Because Model 5 fits negative mean drifts under accuracy (`v_black = -0.878` for `kr`, `-0.179` for `nh`), those variants yield different parameter estimates.

**Lapse mixture and response-time window.** The uniform lapse term on `[0.2, 2.5]` follows Ratcliff & Tuerlinckx (2002). The likelihood evaluates untruncated `g(r_t)` on the `[0.2, 2.5]`-filtered dataset (up to `7.26%` mass lies outside `[0.2, 2.5]` for `kr` accuracy at `x = 16`), whereas plotting (`plots.py`) and `probability_of_light` renormalize over `[0.2, 2.5]`. Full convention-recovery formulas are in the [companion PDF](docs/companion.pdf).

## What the final model says

**Time pressure reduces both response caution and evidence quality.** Model 4 allows instructions to change only caution (`A` and `b - A`). Letting the evidence parameters (`v_black`, `v_white`, and `s`) change as well (Model 5) predicts unseen sessions better in every fold. For all three participants, the scale-invariant drift-to-noise span `(v_white - v_black) / s` (the asymptotic span of `v_light` across extreme brightnesses divided by drift noise; see [fitted parameters](results/parameters.csv)) shrinks under speed instructions: from `3.1` to `2.0` (`jf`), from `5.5` to `2.7` (`kr`), and from `4.1` to `3.3` (`nh`). Rae et al. (2014) reported the same kind of speed-accuracy drift effect.

**Cross-condition scaling caveat.** Model 5 fixes `v_dark(x) + v_light(x) = 1` separately in both speed and accuracy while freeing `s`, `A`, and `b - A`. By an exact analytical rescaling (Donkin, Brown, & Heathcote, 2009), holding `s` equal to `s_accuracy` across instructions multiplies every speed parameter `(v_light, v_dark, s, A, b)` by `c = s_accuracy / s_speed` (`2.64x` for `jf`, `4.27x` for `kr`, `2.34x` for `nh`). That rescaling leaves the likelihood and `(v_white - v_black) / s` strictly invariant while turning the speed drift sum into `c` (and leaving `kr`'s rescaled threshold `b` nearly unchanged: `0.780` accuracy vs. `0.759` rescaled speed).

## What I would not trust

**The value of `t0`.** The pooled baseline puts `t0` near zero, which is too short to perceive a square and press a key. Model 4 gives a plausible `0.18-0.20 s`, so it was tempting to stop there. Model 5 predicts better and puts `t0` at `0.03-0.11 s`. Notice also that Models 4 and 5 constrain `t0` equal across instructions while freeing `A`, which differs from standard LBA speed-accuracy specifications that fix `A` and test instruction-dependent `t0` (Brown & Heathcote, 2008; Rae et al., 2014).

![Loss in fit when t0 is forced to different values](figures/t0_profile.png)

Within each model the data constrain `t0` tightly, yet the two models disagree. The estimate reflects model assumptions more than motor latency, so I do not interpret it.

**Other limits**

- For ambiguous stimuli (`x` in `15..17`) with accuracy stressed, Model 5 still underestimates the slowest answers (90th percentile of `1.34 s` predicted vs. `1.63 s` observed).
- Models 2 and 3 hit optimization box bounds on `t0`, `A`, or `p_guess` for some participants; Models 4 and 5 converge to interior solutions ([parameters](results/parameters.csv)).
- There are only three participants, so this says little about population-level effects.

## How it works

- **Likelihood.** Vectorized closed-form NumPy/SciPy density of "answer A at time t": A finishes at `t` while B is still running. See [`model.py`](src/lba/model.py).
- **Fitting.** Multi-start L-BFGS-B maximum likelihood (4 starts for full fits, 2 inside CV, `ftol = 1e-10`) with BLAS thread capping inside `ProcessPoolExecutor`. Full suite (all 6 models, 5-fold CV, and `t0` profiles) runs in about 2 minutes on 12 cores. See [`fit.py`](src/lba/fit.py) and [`run_analysis.py`](scripts/run_analysis.py).
- **Validation.** 5-fold cross-validation holding out whole sessions. Splitting random trials leaks session-level speed differences (`0.431` random vs. `0.403` session-grouped; Section 4.3 of the [PDF](docs/companion.pdf)).
- **Tests.** Fourteen `pytest` checks verify analytic derivatives against finite differences, asymptotic CDF limits, quadrature normalization, parameter validation, 200k-trial Monte Carlo simulator agreement, offline data/checksum/plotting paths, all 6 model specs, and synthetic parameter recovery (recovering key parameters within tolerance and matching or exceeding the true-parameter log-likelihood).

## Data

The data are from Experiment 1 of Ratcliff & Rouder (1998), distributed as `rr98` in the R package [rtdists](https://github.com/rtdists/rtdists). They are **not included here**: the first run downloads the [original file](https://github.com/rtdists/rtdists/blob/master/data/rr98.rda) from that repository (to `./data/` inside a checkout, `~/.cache/lba-decision-model/` for wheel installs, or `$LBA_DATA_DIR`) and verifies its SHA-256 checksum. I drop the 510 trials flagged there as outliers, leaving 23,848 trials. Columns are documented in the [rtdists reference](https://github.com/rtdists/rtdists/blob/master/R/rr98-data.R).

## Run it

Requires Python 3.12+ for the pinned `requirements.txt` environment. First run downloads the 58 KB dataset once.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # exact versions used for the published results
pip install -e . --no-deps                # install package in editable mode
pytest                                    # under 10 seconds
lba-check                                 # verify dataset download and checksum
python scripts/run_analysis.py --figures  # print report and redraw figures in under 5 seconds
python scripts/run_analysis.py            # full fits, 5-fold CV, t0 profiles, and figures (~2 min on 12 cores)
python scripts/make_animation.py          # regenerate the race animation (requires ffmpeg)
```

`pyproject.toml` lists the direct dependencies and dev tools (`ruff`, `mypy`, `pytest`). `requirements.txt` pins every package, including indirect dependencies, generated with [pip-tools](https://github.com/jazzband/pip-tools).

```
src/lba/    data.py      download, SHA-256 check, and load the trials
            model.py     the race: closed-form formulas, guards, and simulator
            fit.py       the five models and the S-curve check, fitting and scoring
            baseline.py  logistic regression, for comparison
            plots.py     figures
scripts/    run_analysis.py (fits, diagnostics, figures), make_animation.py
docs/       mathematical companion (LaTeX and PDF)
results/    scores and fitted parameters as CSV
```

## Credits

This builds on an undergraduate research project by **Haley Daniel**, supervised by Guido Mazzuca. Haley derived the response-time distributions, implemented the baseline model in Python, and compared it with these data ([project post](https://gmazzuca.github.io/blog/2026/LBA_model/)). The stimulus-dependent models, cross-validation, logistic baseline, convention checks, and `t0` profile-likelihood analysis were added in this repository.

**References**

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153-178. [doi](https://doi.org/10.1016/j.cogpsych.2007.12.002)
- Donkin, C., Brown, S. D., & Heathcote, A. (2009). The overconstraint of response time models: Rethinking the scaling problem. *Psychonomic Bulletin & Review*, 16(6), 1129-1135. [doi](https://doi.org/10.3758/PBR.16.6.1129)
- Rae, B., Heathcote, A., Donkin, C., Averell, L., & Brown, S. (2014). The hare and the tortoise: Emphasizing speed can change the evidence used to make decisions. *JEP: Learning, Memory, and Cognition*, 40(5), 1226-1243. [doi](https://doi.org/10.1037/a0036801)
- Ratcliff, R., & Rouder, J. N. (1998). Modeling response times for two-choice decisions. *Psychological Science*, 9(5), 347-356. [doi](https://doi.org/10.1111/1467-9280.00067) (source of the data)
- Ratcliff, R., & Tuerlinckx, F. (2002). Estimating parameters of the diffusion model: Approaches to dealing with contaminant reaction times and parameter variability. *Psychonomic Bulletin & Review*, 9(3), 438-481. [doi](https://doi.org/10.3758/BF03196302)
- Terry, A., Marley, A. A. J., Barnwal, A., Wagenmakers, E.-J., Heathcote, A., & Brown, S. D. (2015). Generalising the drift rate distribution for linear ballistic accumulators. *Journal of Mathematical Psychology*, 68-69, 49-58. [doi](https://doi.org/10.1016/j.jmp.2015.09.002)
