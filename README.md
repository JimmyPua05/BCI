# EEGMMIDB data and subject splits

Loads PhysioNet EEG Motor Movement/Imagery Dataset runs 4, 8 and 12 (imagined left vs right fist). Source: https://physionet.org/content/eegmmidb/1.0.0/

## Setup and audit

Use Python 3 with MNE and NumPy installed. Obtain EDF files from PhysioNet and point the loader at their root directory. Files may be in subject subfolders; each SnnnRrr.edf must appear exactly once under the root.

Run: `python3 bci_loader.py /path/to/edf-root split100.json --report audit100.csv`.

The CSV records every subject/run, status, sample count and error. Failures are logged and the command exits 1 if any run fails. It checks 64 channels, 160 Hz, nonempty finite data and T1/T2 annotations; it does not silently replace missing subjects or files.

## Split policy

`split100.json`: train S001-S008, S011-S042 and S051-S087 plus S089-S090 (79); test S009-S010, S043-S050, S091 and S093-S099 (18). These fixed, ordered, non-random splits are nested. All runs for a subject stay together. S088, S092 and S100 are explicitly excluded because their EDFs use 128 Hz rather than the required 160 Hz.

Keep test subjects untouched until final evaluation. Fit learned preprocessing and model selection only on training subjects; use subject-grouped validation within training. The small, ordered holdout may not represent all 109 subjects.

## API and limitations

`read_manifest(path)` validates the lists and runs. `load_run(root, subject, run)` returns `(raw, path)` as an MNE Raw object with annotations; close the raw when finished. For these runs T1 is left-fist imagery, T2 is right-fist imagery and T0 is rest. Epoching, filtering, artifact handling and classification are not performed here.

Syntax and split integrity were checked locally. With MNE 1.13.2, S001R04 loaded (64 channels, 160 Hz, 20,000 samples, T0/T1/T2). A synthetic audit logged missing files and an invalid EDF. Audits for the 100-subject splits are complete; this is not a complete data quality assessment.

Local audit (runs 4, 8, and 12):
- `audit100.csv` now contains the 291 runs for the 97 included subjects: 291 ok, 0 included-subject errors. Among these runs, sample counts are 19,680 (220 runs), 19,840 (17 runs), or 20,000 (54 runs), i.e., ~123-125 s at 160 Hz.

S088 (train), S092 (test), and S100 (test) are excluded from `split100.json` and `audit100.csv`. Their EDF folders remain in place. Header inspection showed those 9 excluded files have 64 channels and T0/T1/T2 annotations, but are recorded at 128 Hz instead of 160 Hz (S088: 15,872 samples; S092: 15,872 samples; S100: 15,744 samples). They may be resampled from 128 Hz to 160 Hz in a separate preprocessing workflow if desired.
