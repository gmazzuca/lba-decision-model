# Modeling fast decisions as a race

How do people choose between two options in under a second, and what changes when they are told to hurry?

This project fits a **Linear Ballistic Accumulator (LBA)** to 23,848 real decisions, finds out why a first version was wrong, fixes it, and tests the fix on unseen data.

**In short**

- **The fix works.** On unseen sessions, the final model gives what people actually did about **43% more probability**, on average, than the first version. It wins for all three people, in all 15 tests.
- **It does more than a standard classifier.** It predicts the answers as well as logistic regression (87% correct), and also how long they take.
- **Hurrying costs more than care.** Under time pressure, the evidence people use gets worse too.

![Animation of two accumulators racing to a threshold, for an easy and a hard stimulus](figures/race.gif)

*Simulated with the fitted parameters of one participant. Evidence for each answer climbs at a random speed, and the first to reach the threshold decides the answer and the response time. The gray strip is time spent on seeing and pressing the key (`t0`). [MP4 version](figures/race.mp4)*

**Want the mathematics?** The [companion PDF](docs/companion.pdf) derives the model, the fitting and the scoring step by step.

## The result

Three people judged whether squares of black and white pixels were "dark" or "light", with either speed or accuracy stressed. I compared five models, each adding one idea to the one before:

![Bar chart of held-out score for the five models](figures/model_comparison.png)

| Model | Parameters | BIC (lower is better) | Score on unseen sessions (higher is better) |
|---|---:|---:|---:|
| 1. Original: one fit for everyone | 10 | −2,596 | 0.047 |
| 2. Separate fit per person | 30 | −5,038 | 0.086 |
| 3. + occasional lapses | 36 | −5,665 | 0.100 |
| 4. + drift depends on the stimulus | 33 | −17,788 | 0.348 |
| 5. + instructions change evidence too | 42 | **−20,227** | **0.403** |
| Check: model 5 with a free drift per brightness bin | 90 | −19,275 | 0.391 |

The score is the average log-likelihood per trial. Only differences matter: 0.356 between models 5 and 1 means e^0.356 ≈ 1.43 times the probability density, hence the 43%.

**Is the win consistent?** Leaving out two of each person's ten sessions at a time gives 15 tests. Model 5 scores higher than every other model in all of them ([all scores](results/held_out_by_fold.csv)).

### Against a standard baseline

Logistic regression on brightness and instruction cannot predict times, so this comparison uses the answers only:

| Predicting the answer on unseen sessions | Correct | Log-likelihood per trial |
|---|---:|---:|
| Original model | 71.4% | −0.599 |
| Logistic regression | 87.3% | −0.318 |
| Final model | 87.3% | **−0.312** |

Here the two are about equal. The race model is worth having because the same parameters also predict the response times, and each one has a meaning.

## What was wrong with the first model

Its overall response-time histograms looked good, which hid two problems.

**It ignored the stimulus.** A nearly white square and a 50/50 square got the same predicted speed and accuracy. Real answers depend strongly on brightness:

![Choices and response times against brightness, for data, original and final model](figures/choices_and_times.png)

**It predicted a noisy label.** The first model described *correct* and *incorrect* answers. But each square was drawn from one of two overlapping distributions, and "correct" only means the answer matched that hidden source. Even among the blackest squares, about 5% came from the "light" source. The new models predict the answer itself, dark or light.

![Response-time distributions for easy and hard stimuli](figures/rt_distributions.png)

## A choice I made: the S-curve

In models 4 and 5, the drift toward "light" follows an S-shaped (logistic) curve in brightness: it changes fastest where squares are ambiguous and levels off where they look clearly black or white.

This is my choice, not part of the standard LBA. The authors of rtdists, for example, [fit these data](https://github.com/rtdists/rtdists/blob/master/vignettes/reanalysis_rr98.Rmd) with a separate drift for each of five brightness bins. As a check, I refitted model 5 with a free drift for each of 11 bins. The free drifts follow nearly the same curve ([fitted values](results/parameters.csv)) and predict slightly worse, with more than twice the parameters.

## What the final model says

**Under time pressure, people do not only become less careful. The evidence they use gets worse.** The simplest story is that hurrying just lowers the threshold (model 4). Letting the evidence change as well (model 5) predicts unseen sessions better. For all three people, the gap between "light" and "dark" evidence, relative to its noise, shrinks under speed instructions: from 3.1 to 2.0, from 5.5 to 2.7, and from 4.1 to 3.3. Rae et al. (2014) argued for the same kind of effect.

## What I would not trust

**The value of `t0`.** The first model put it near zero, which is too short to see a square and press a key. Model 4 gives a plausible 0.18–0.20 s, so it was tempting to stop there. But model 5 predicts better and puts `t0` at only 0.03–0.11 s.

![Loss in fit when t0 is forced to different values](figures/t0_profile.png)

Within each model the data constrain `t0` well, yet the two models disagree. The estimate reflects the assumptions more than the brain, so I do not interpret it.

**Other limits**

- For hard stimuli with accuracy stressed, the final model still underestimates the slowest answers (90th percentile of 1.34 s against 1.63 s observed).
- There are only three people, so this says little about people in general.

## How it works

- **Likelihood.** The density of "answer A at time t" has a closed form: A finishes at `t` and B has not finished yet. See [`model.py`](src/lba/model.py).
- **Fitting.** Maximum likelihood from several starting points. See [`fit.py`](src/lba/fit.py).
- **Validation.** 5-fold cross-validation that holds out whole sessions. With random trials, the model would already have seen part of the session it is tested on (Section 4.3 of the [PDF](docs/companion.pdf)).
- **Tests.** They check the formulas against numerical integration and simulation, and check that fitting simulated data recovers the parameters that generated it.

## Data

The data are from Experiment 1 of Ratcliff & Rouder (1998), distributed as `rr98` in the R package [rtdists](https://github.com/rtdists/rtdists). They are **not included here**: the first run downloads the [original file](https://github.com/rtdists/rtdists/blob/master/data/rr98.rda) from that repository and checks that it is the expected version. I drop the 510 trials flagged there as outliers, which leaves 23,848. The columns are described in the [rtdists documentation](https://github.com/rtdists/rtdists/blob/master/R/rr98-data.R).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # the exact versions the results were made with
pip install -e . --no-deps         # this package, without touching those versions
pytest                             # under a minute
python scripts/run_analysis.py     # all fits and figures, about two minutes on 12 cores
python scripts/make_animation.py   # the animation, needs ffmpeg
```

`pyproject.toml` lists the direct dependencies. `requirements.txt` pins every package, including the indirect ones, and notes which package needs each; it is generated from `pyproject.toml` with [pip-tools](https://github.com/jazzband/pip-tools), using the command in its header.

```
src/lba/    data.py      download and load the trials
            model.py     the race: formulas and simulator
            fit.py       the five models and the S-curve check, fitting and scoring
            baseline.py  logistic regression, for comparison
            plots.py     figures
scripts/    run everything, make the animation
docs/       mathematical companion (LaTeX and PDF)
results/    scores and fitted parameters as CSV
```

## Credits

This builds on an undergraduate research project by **Haley Daniel**, supervised by Guido Mazzuca. Haley derived the response-time distributions, implemented the first model in Python and compared it with these data ([project post](https://gmazzuca.github.io/blog/2026/LBA_model/)). The stimulus-dependent models, cross-validation, baseline and `t0` analysis were added in this repository.

**References**

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi](https://doi.org/10.1016/j.cogpsych.2007.12.002)
- Ratcliff, R., & Rouder, J. N. (1998). Modeling response times for two-choice decisions. *Psychological Science*, 9(5), 347–356. [doi](https://doi.org/10.1111/1467-9280.00067) (source of the data)
- Rae, B., Heathcote, A., Donkin, C., Averell, L., & Brown, S. (2014). The hare and the tortoise: Emphasizing speed can change the evidence used to make decisions. *JEP: Learning, Memory, and Cognition*, 40(5), 1226–1243. [doi](https://doi.org/10.1037/a0036801)
