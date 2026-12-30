"""Part 2: turn raw EEGMMIDB runs into clean epochs (trials x channels x time).

Steps, per run:
  load (Person 1's loader) -> trim zero padding -> fix channel names
  -> find and interpolate bad channels -> average reference
  -> optional notch -> band-pass -> cut epochs around T1/T2 -> drop artifact trials

Every step uses only the run it is applied to and never looks at the labels, so
nothing leaks from test subjects into training subjects.

Command line:
  python3 preprocessing.py data split100.json --max-subject 10
In code:
  from preprocessing import load_epochs
  X, y, groups = load_epochs("data/epochs/mubeta", manifest["train_subjects"])
"""

from __future__ import annotations
import argparse, csv, logging
from pathlib import Path

import mne
import numpy as np

from bci_loader import RUNS, load_run, read_manifest

BANDS = {"mubeta": (8.0, 30.0), "mu": (8.0, 13.0), "beta": (13.0, 30.0), "broad": (1.0, 40.0)}

EPOCH_TMIN, EPOCH_TMAX = -1.0, 3.9   # saved epoch, seconds from the cue
MI_TMIN, MI_TMAX = 0.5, 3.5          # default window handed to feature extraction
TRANSITION_HZ = 2.0                  # filter roll-off width on each side

AMPLITUDE_FACTOR = 5.0               # bad if 5x larger/smaller than the median channel
MIN_CORRELATION = 0.4                # a 1 s window is "disconnected" below this
MAX_BAD_WINDOWS = 0.4                # bad if disconnected in more than 40% of windows
REJECT_FACTOR = 4.0                  # drop a trial if a channel swings 4x more than it usually does


def trim_padding(raw):
    """Remove the constant samples some EDF files have at the end. Returns how many."""
    data = raw.get_data()
    changing = np.flatnonzero((data != data[:, -1:]).any(axis=0))
    padded = raw.n_times - 1 - changing[-1]
    if padded > 1:
        raw.crop(tmax=raw.times[changing[-1]])
        return int(padded)
    return 0


def find_bad_channels(raw):
    """Flag channels with an extreme amplitude or that do not follow any other channel."""
    sfreq = raw.info["sfreq"]
    data = mne.filter.filter_data(raw.get_data(), sfreq, 1.0, 45.0, verbose="ERROR")

    spread = data.std(axis=1)
    ratio = spread / np.median(spread)
    bad = (ratio > AMPLITUDE_FACTOR) | (ratio < 1 / AMPLITUDE_FACTOR)

    # Neighbouring electrodes record nearly the same signal, so a working channel
    # always correlates with something. Average the two best matches per 1 s window.
    size = int(sfreq)
    windows = data.shape[1] // size
    disconnected = np.zeros(len(data))
    for w in range(windows):
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.nan_to_num(np.corrcoef(data[:, w * size:(w + 1) * size])))
        np.fill_diagonal(corr, 0)
        disconnected += np.sort(corr, axis=1)[:, -2:].mean(axis=1) < MIN_CORRELATION
    bad |= disconnected / windows > MAX_BAD_WINDOWS
    return [name for name, flag in zip(raw.ch_names, bad) if flag]


def band_pass(raw, band):
    """Zero-phase FIR band-pass of a copy of the run."""
    low, high = BANDS[band]
    return raw.copy().filter(low, high, l_trans_bandwidth=min(TRANSITION_HZ, low),
                             h_trans_bandwidth=TRANSITION_HZ, fir_design="firwin",
                             phase="zero", verbose="ERROR")


def cut_epochs(raw, events):
    return mne.Epochs(raw, events, {"left": 1, "right": 2}, EPOCH_TMIN, EPOCH_TMAX,
                      baseline=None, preload=True, verbose="ERROR")


def find_artifact_trials(epochs):
    """Trials where any channel's peak-to-peak is far above that channel's median in this run.

    The limit is relative because normal amplitude differs more than 10x between subjects,
    so one fixed microvolt limit would delete some subjects completely.
    """
    size = np.ptp(epochs.get_data(tmin=0, tmax=EPOCH_TMAX), axis=2)      # trials x channels
    return np.flatnonzero((size / np.median(size, axis=0)).max(axis=1) > REJECT_FACTOR).tolist()


def preprocess_run(root, subject, run, band="mubeta", notch=None):
    """Return (epochs, y, info) for one run. epochs is an MNE Epochs object in volts."""
    raw, _ = load_run(root, subject, run)
    padded = trim_padding(raw)
    mne.datasets.eegbci.standardize(raw)              # "Fc5." -> "FC5"
    raw.set_montage("standard_1005", verbose="ERROR")  # positions, needed to interpolate

    # Repair bad channels BEFORE the average reference, otherwise they spread to all 64.
    raw.info["bads"] = bads = find_bad_channels(raw)
    if bads:
        raw.interpolate_bads(verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    # Filter the continuous run, not the epochs, so filter edge effects stay outside trials.
    if notch:
        raw.notch_filter(notch, verbose="ERROR")
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR")
    mubeta = cut_epochs(band_pass(raw, "mubeta"), events)
    if len(mubeta) != len(events):
        raise ValueError(f"{len(events) - len(mubeta)} trials do not fit inside the recording")

    # Always judge artifacts on the mu+beta signal, so every --band keeps the same trials.
    dropped = find_artifact_trials(mubeta)
    epochs = mubeta if band == "mubeta" else cut_epochs(band_pass(raw, band), events)
    epochs.drop(dropped, reason="artifact", verbose="ERROR")
    y = epochs.events[:, 2] - 1          # 0 = imagined left fist, 1 = imagined right fist
    info = {"subject": subject, "run": run, "padding_samples": padded,
            "bad_channels": " ".join(bads), "trials": len(events), "kept": len(y),
            "left_kept": int((y == 0).sum()), "right_kept": int((y == 1).sum()),
            "dropped_trials": " ".join(str(i) for i in dropped)}
    return epochs, y, info


def preprocess_subject(root, subject, band="mubeta", notch=None):
    """Return (arrays, infos) for one subject. arrays holds X in microvolts, y, run, ..."""
    X, y, run_ids, infos = [], [], [], []
    for run in RUNS:
        epochs, labels, info = preprocess_run(root, subject, run, band, notch)
        X.append(epochs.get_data() * 1e6)
        y.append(labels)
        run_ids.append(np.full(len(labels), run))
        infos.append(info)
    arrays = {"X": np.concatenate(X).astype(np.float32), "y": np.concatenate(y).astype(np.int64),
              "run": np.concatenate(run_ids), "times": epochs.times,
              "ch_names": np.array(epochs.ch_names), "sfreq": epochs.info["sfreq"]}
    return arrays, infos


def load_epochs(folder, subjects, tmin=MI_TMIN, tmax=MI_TMAX, channels=None):
    """Load saved epochs for many subjects.

    X      : (trials, channels, times) in microvolts, cropped to tmin..tmax seconds after the cue
    y      : 0 = left, 1 = right
    groups : subject number of each trial, for subject-grouped cross-validation
    channels, e.g. ["C3", "Cz", "C4"], keeps only those channels, in that order.
    """
    X, y, groups = [], [], []
    for subject in subjects:
        with np.load(Path(folder) / f"S{subject:03d}.npz") as f:
            names = f["ch_names"].tolist()
            picks = [names.index(c) for c in channels] if channels else slice(None)
            keep = (f["times"] >= tmin - 1e-6) & (f["times"] <= tmax + 1e-6)
            X.append(f["X"][:, picks][:, :, keep])
            y.append(f["y"])
            groups.append(np.full(len(f["y"]), subject))
    return np.concatenate(X), np.concatenate(y), np.concatenate(groups)


def main():
    parser = argparse.ArgumentParser(description="Preprocess EEGMMIDB imagined left/right runs")
    parser.add_argument("root", help="Directory containing EDF files")
    parser.add_argument("manifest", help="JSON subject split manifest")
    parser.add_argument("--out", default="data/epochs", help="Output directory")
    parser.add_argument("--band", choices=BANDS, default="mubeta")
    parser.add_argument("--notch", type=float, help="Also notch this frequency, e.g. 60")
    parser.add_argument("--max-subject", type=int, default=109,
                        help="Only subjects up to this number: 10 or 50 give the nested smaller splits")
    args = parser.parse_args()

    manifest = read_manifest(args.manifest)
    folder = Path(args.out) / args.band
    folder.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for split in ("train", "test"):
        for subject in manifest[f"{split}_subjects"]:
            if subject > args.max_subject:
                continue
            try:
                arrays, infos = preprocess_subject(args.root, subject, args.band, args.notch)
            except Exception as exc:
                logging.warning("S%03d failed: %s", subject, exc)
                failed += 1
                continue
            np.savez(folder / f"S{subject:03d}.npz", **arrays)
            rows += [{"split": split, **info} for info in infos]
            print(f"S{subject:03d} {split:5s} X={arrays['X'].shape}")
    if rows:
        with (folder / "preprocessing_log.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        kept, total = sum(r["kept"] for r in rows), sum(r["trials"] for r in rows)
        print(f"{len(rows) // len(RUNS)} subjects, {kept}/{total} trials kept, {failed} failed. Saved to {folder}")
    return 1 if failed or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
