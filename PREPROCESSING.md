# Part 2: Preprocessing

Turns the raw runs 4, 8 and 12 into clean epochs (trials × channels × time), using the loader and split from Part 1.

## Run it

```
pip install -r requirements.txt
python3 preprocessing.py data split100.json --max-subject 10    # 10-subject pilot, about 10 s
python3 preprocessing.py data split100.json --max-subject 50    # 50 subjects, under 1 min
python3 preprocessing.py data split100.json                     # all 97 subjects, about 1 min
```

`data` is the folder with the EDF files. `--max-subject 10` and `50` give exactly the same train/test subjects as the earlier `split10.json` and `split50.json`. Add `--band mu`, `beta` or `broad` for other bands. Every band keeps the same trials in the same order, so mu and beta features can be joined.

## Use the output (Parts 3, 4 and 5)

```python
from bci_loader import read_manifest
from preprocessing import load_epochs

split = read_manifest("split100.json")
train = [s for s in split["train_subjects"] if s <= 10]
X, y, groups = load_epochs("data/epochs/mubeta", train)
X3, y, groups = load_epochs("data/epochs/mubeta", train, channels=["C3", "Cz", "C4"])
```

| Item | Meaning |
|---|---|
| `X` | (trials, 64, 481), microvolts, 160 Hz, 0.5 to 3.5 s after the cue |
| `y` | 0 = imagined left fist (T1), 1 = imagined right fist (T2) |
| `groups` | subject number of each trial, for `GroupKFold` |

The files store the longer epoch, −1.0 to 3.9 s (785 samples), so `tmin` and `tmax` in `load_epochs` can be changed without preprocessing again. `preprocessing_log.csv` records the bad channels and dropped trials of every run.

| Set | Train trials | Test trials | Kept |
|---|---|---|---|
| 10 subjects | 355 | 90 | 445 of 450 |
| 50 subjects | 1783 | 441 | 2224 of 2250 |
| 97 subjects | 3520 | 795 | 4315 of 4365 |

Classes stay balanced: 2179 left and 2136 right over the 97 subjects.

## What each step does and why

| # | Step | Setting | Why |
|---|---|---|---|
| 1 | Trim padding | constant samples at the end | 71 of 291 files end in 80 or 144 samples of padding. Filtering across that jump creates a false transient. |
| 2 | Names and positions | `Fc5.` becomes `FC5`, standard 10-05 layout | Lets everyone pick C3, Cz and C4 by name. Positions are needed for step 3. |
| 3 | Bad channels | amplitude over 5× or under 1/5 of the median channel, or no correlation (< 0.4) with other channels in over 40% of 1 s windows; replaced by spherical-spline interpolation | Found in 40 of 291 runs, at most 2 channels per run, mostly T9/T10 at the ears. Interpolating keeps 64 channels for every subject. |
| 4 | Average reference | after step 3 | Removes activity shared by all electrodes so local motor activity stands out. Doing it before the repair would spread a bad channel to all the others. |
| 5 | Band-pass | 8–30 Hz, zero-phase FIR, 2 Hz roll-off | Keeps mu (8–13) and beta (13–30), the rhythms that weaken over the motor cortex during imagery. Zero-phase means no time shift. It runs on the continuous recording so filter edge effects stay out of the trials. |
| 6 | Notch | off, optional `--notch 60` | Mains noise here is 60 Hz and very strong in some runs, but the band-pass already cuts 60 Hz by 85 dB. Adding a notch gave the same accuracy. |
| 7 | Epochs | −1.0 to 3.9 s around T1/T2 | Trials last about 4.1 s. In 14 runs the recording ends 3.99 s after the last cue, so a 4.0 s epoch would silently lose that trial. |
| 8 | Drop artifacts | a channel's peak-to-peak over 4× its own median in that run | Removes 50 trials (1.1%). The limit is relative because typical amplitude differs more than 10× between subjects; a fixed 100 µV limit deleted about two thirds of all trials. |
| 9 | Default window | 0.5 to 3.5 s | Explained below. |

![Spectrum before and after](figures/filter_effect.png)

## Why the window starts at 0.5 s

I tested left vs right accuracy with a small CSP + LDA check: 5 folds, subjects never shared between folds, 79 training subjects only.

| Channels | −1 to 0 s | 0 to 0.5 s | 0.5 to 2.5 s | 0.5 to 3.5 s |
|---|---|---|---|---|
| Motor cortex (21) | 52.3% | 61.2% | 63.5% | 61.3% |
| Forehead (12) | 50.0% | **66.8%** | 51.0% | 51.3% |
| All 64 | 51.5% | **69.6%** | 63.5% | 62.8% |

The first 0.5 s gives the highest score, but the forehead channels alone reach 66.8% there and fall to chance afterwards. The target appears on the left or right of the screen, so this is most likely the eyes moving towards it, not motor imagery. (The dataset has no eye electrodes, so this is inferred, not measured directly.) **Please do not start the window at 0 s: accuracy would go up for the wrong reason.**

The end point matters less: 2.5 s and 3.5 s differ by less than the error bars. I kept 3.5 s because a longer window gives a steadier power estimate and finer frequency resolution.

![Accuracy per region and window](figures/window_check.png)

## Why 8–30 Hz

Same check, 0.5 to 3.5 s window:

| Band | All 64 | Motor cortex | Forehead |
|---|---|---|---|
| Mu + beta, 8–30 Hz | 62.8% | 61.3% | 51.3% |
| Mu, 8–13 Hz | 62.0% | 61.0% | 51.4% |
| Beta, 13–30 Hz | 61.5% | 60.6% | 51.9% |
| Broad, 1–40 Hz | 59.6% | 58.0% | 56.8% |

The broad band is worse on the motor channels and lets the forehead channels carry label information again, because eye signals are mostly below 8 Hz. The first three bands are too close to rank.

## Does the output show motor imagery?

Yes. Power drops after the cue, and more strongly on the side opposite the imagined hand: C3 drops more for the right fist (−19.9% vs −16.9%), C4 more for the left fist (−17.1% vs −11.9%). Values are for the median training subject, 0.5 to 3.5 s.

![Power over C3 and C4](figures/lateralisation.png)

## Notes for the next parts

- **Do not z-score each trial or channel before computing bandpower or CSP.** The information is in the variance, and z-scoring sets every variance to 1. Scale the features instead, fitted on training subjects only.
- **Use regularised CSP** (for example `CSP(reg="ledoit_wolf")`). Average referencing makes the 64 channels linearly dependent (rank 63, lower after interpolation), so plain CSP can be unstable.
- **Split by subject** with `groups`. Random trial splits put the same person in train and test.
- **No leakage from this part.** Each run is processed using only itself, and labels are never used to clean the data. The accuracy checks above used training subjects only; test subjects were only looked at for signal quality, never for labels.

## Limits

- Bad-channel repair and trial rejection did not raise accuracy (changes were under 1 point, within error). They are there for data validity.
- No ICA. Blinks are mostly below 8 Hz, and with about 45 trials per subject, choosing components by hand would be hard to reproduce. Some muscle activity above 20 Hz may remain.
- S088, S092 and S100 stay excluded, as decided in Part 1 (128 Hz recordings).

`python3 preprocessing_checks.py data split100.json data/epochs/mubeta` regenerates the figures and the accuracy table. The other-band rows come from running it on the `mu`, `beta` and `broad` folders. The notch, repair and rejection comparisons were one-off tests and are not in the script.
