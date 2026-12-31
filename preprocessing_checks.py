"""Evidence behind the choices in preprocessing.py. Uses TRAINING subjects only.

  python3 preprocessing_checks.py data split100.json data/epochs/mubeta

Writes to figures/:
  filter_effect.png    spectrum of one noisy run before and after preprocessing
  lateralisation.png   mu+beta power over C3 and C4 for left and right imagery
  window_check.png     left/right accuracy per scalp region and time window
and prints the accuracy table. The classifier here is a small CSP + LDA used only as
a check; it is not the project's baseline model.
"""

from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from bci_loader import load_run, read_manifest
from preprocessing import BANDS, EPOCH_TMAX, MI_TMAX, MI_TMIN, load_epochs, preprocess_run

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titlesize": 11,
                     "axes.titlecolor": INK, "legend.frameon": False, "savefig.dpi": 160})

REGIONS = {
    "Motor cortex (21 channels)": "FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 "
                                  "CP5 CP3 CP1 CPz CP2 CP4 CP6".split(),
    "Forehead, near the eyes (12)": "Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F6 F8".split(),
    "All 64 channels": None,
}
WINDOWS = [(-1.0, 0.0), (0.0, 0.5), (0.5, 1.5), (0.5, 2.5), (0.5, 3.5), (1.0, 3.9)]


def covariances(X):
    """Trace-normalised covariance per trial, so overall amplitude does not matter."""
    X = X - X.mean(axis=2, keepdims=True)
    C = np.einsum("nct,ndt->ncd", X, X)
    return C / np.trace(C, axis1=1, axis2=2)[:, None, None]


def csp_lda_accuracy(C_train, y_train, C_test, y_test, pairs=3, shrink=0.05):
    eye = np.eye(C_train.shape[1]) / C_train.shape[1]
    left, right = [(1 - shrink) * C_train[y_train == k].mean(axis=0) + shrink * eye for k in (0, 1)]
    _, vectors = eigh(left, left + right)
    W = vectors[:, np.r_[:pairs, -pairs:0]]
    features = [np.log(np.einsum("ck,ncd,dk->nk", W, C, W)) for C in (C_train, C_test)]
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features[0], y_train)
    return model.predict(features[1]) == y_test


def cross_subject_accuracy(X, y, groups, folds=5):
    """Mean and standard error over subjects; every subject is tested by a model that never saw it."""
    C, subjects, scores = covariances(X.astype(float)), np.unique(groups), []
    for k in range(folds):
        test = np.isin(groups, subjects[k::folds])
        correct = csp_lda_accuracy(C[~test], y[~test], C[test], y[test])
        scores += [correct[groups[test] == s].mean() for s in subjects[k::folds]]
    return np.mean(scores), np.std(scores) / np.sqrt(len(scores))


def plot_window_check(folder, subjects, out):
    results = {}
    print(f"{'region':30s}" + "".join(f"{a:>6.1f}..{b:<4.1f}" for a, b in WINDOWS))
    for name, channels in REGIONS.items():
        results[name] = [cross_subject_accuracy(*load_epochs(folder, subjects, a, b, channels))
                         for a, b in WINDOWS]
        print(f"{name:30s}" + "".join(f"{100 * m:>10.1f}% " for m, _ in results[name]))

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for i, ((name, values), color) in enumerate(zip(results.items(), (BLUE, ORANGE, AQUA))):
        mean, err = 100 * np.array(values).T
        x = np.arange(len(WINDOWS)) + (i - 1) * 0.2
        ax.errorbar(x, mean, yerr=err, fmt="o", ms=8, color=color, elinewidth=2, label=name)
    ax.axhline(50, color=MUTED, lw=1, ls="--")
    ax.text(len(WINDOWS) - 0.55, 50.4, "chance", color=MUTED, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(range(len(WINDOWS)), [f"{a:g} to {b:g} s" for a, b in WINDOWS])
    ax.set(ylabel="Left vs right accuracy (%)", xlabel="Time window relative to the cue", ylim=(46, 74))
    ax.set_title("In the first 0.5 s the forehead alone separates left from right: likely eye movement")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper left", fontsize=9, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(out / "window_check.png")


def plot_filter_effect(root, subject, run, out):
    raw, _ = load_run(root, subject, run)
    epochs, _, _ = preprocess_run(root, subject, run)
    settings = dict(fmin=1, fmax=79, n_fft=320, verbose="ERROR")
    before, freqs = mne.time_frequency.psd_array_welch(raw.get_data() * 1e6, 160, **settings)
    after, _ = mne.time_frequency.psd_array_welch(epochs.get_data() * 1e6, 160, **settings)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.axvspan(*BANDS["mubeta"], color=GRID, alpha=0.5, lw=0)
    ax.semilogy(freqs, np.median(before, axis=0), color=ORANGE, lw=2, label="Raw")
    ax.semilogy(freqs, np.median(after.mean(axis=0), axis=0), color=BLUE, lw=2, label="Preprocessed")
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (µV²/Hz), median channel", xlim=(1, 79), ylim=(1e-6, None))
    ax.set_title(f"The 8–30 Hz band-pass also removes the 60 Hz mains peak (S{subject:03d}, run {run})")
    ax.legend(loc="upper right", bbox_to_anchor=(0.72, 1))
    fig.tight_layout()
    fig.savefig(out / "filter_effect.png")


def plot_lateralisation(folder, subjects, out):
    """Average power change from the 1 s before the cue, over subjects."""
    curves = {0: [], 1: []}
    for s in subjects:
        X, y, _ = load_epochs(folder, [s], -1.0, EPOCH_TMAX, ["C3", "C4"])
        times = np.linspace(-1.0, EPOCH_TMAX, X.shape[2])
        power = uniform_filter1d(X.astype(float) ** 2, 80, axis=2)        # 0.5 s smoothing
        for k in curves:
            mean = power[y == k].mean(axis=0)
            base = mean[:, (times >= -0.75) & (times <= -0.25)].mean(axis=1, keepdims=True)
            curves[k].append(100 * (mean / base - 1))
    shown = (times >= -0.75) & (times <= EPOCH_TMAX - 0.25)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, ("C3 (left hemisphere)", "C4 (right hemisphere)"))):
        ax.axvspan(MI_TMIN, MI_TMAX, color=GRID, alpha=0.5, lw=0)
        for k, label, color in ((0, "Imagined left fist", BLUE), (1, "Imagined right fist", ORANGE)):
            ax.plot(times[shown], np.median(curves[k], axis=0)[c, shown], color=color, lw=2, label=label)
        ax.axvline(0, color=MUTED, lw=1)
        ax.axhline(0, color=GRID, lw=1)
        ax.set(xlabel="Seconds from the cue", title=name)
    axes[0].set_ylabel("8–30 Hz power change (%)\nmedian subject")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "lateralisation.png")
    a, b = [np.array(curves[k])[:, :, (times >= MI_TMIN) & (times <= MI_TMAX)].mean(axis=2) for k in (0, 1)]
    for c, name in enumerate(("C3", "C4")):
        print(f"{name}: median power change, left {np.median(a[:, c]):.1f}%, right {np.median(b[:, c]):.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Figures and checks for the preprocessing choices")
    parser.add_argument("root", help="Directory containing EDF files")
    parser.add_argument("manifest", help="JSON subject split manifest")
    parser.add_argument("epochs", help="Folder written by preprocessing.py, e.g. data/epochs/mubeta")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--psd-run", type=int, nargs=2, default=(5, 4), metavar=("SUBJECT", "RUN"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    subjects = [s for s in read_manifest(args.manifest)["train_subjects"]
                if (Path(args.epochs) / f"S{s:03d}.npz").exists()]
    print(f"{len(subjects)} training subjects")
    plot_filter_effect(args.root, *args.psd_run, out)
    plot_lateralisation(args.epochs, subjects, out)
    plot_window_check(args.epochs, subjects, out)


if __name__ == "__main__":
    main()
