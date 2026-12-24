# EEGMMIDB data and subject splits

Loads PhysioNet EEG Motor Movement/Imagery Dataset runs 4, 8 and 12 (imagined left vs right fist). Source: https://physionet.org/content/eegmmidb/1.0.0/

## Setup and audit

Use Python 3 with MNE and NumPy installed. Obtain EDF files from PhysioNet and point the loader at their root directory. Files may be in subject subfolders; each SnnnRrr.edf must appear exactly once under the root.

Run: `python3 bci_loader.py /path/to/edf-root split10.json --report audit10.csv`. For the larger cohort, substitute `split50.json` and `audit50.csv`.

The CSV records every subject/run, status, sample count and error. Failures are logged and the command exits 1 if any run fails. It checks 64 channels, 160 Hz, nonempty finite data and T1/T2 annotations; it does not silently replace missing subjects or files.

## Split policy

`split10.json`: train S001-S008; test S009-S010. `split50.json`: train S001-S008 and S011-S042; test S009-S010 and S043-S050. These fixed, ordered, non-random splits are nested. All runs for a subject stay together. Document exclusions rather than moving subjects across splits.

Keep test subjects untouched until final evaluation. Fit learned preprocessing and model selection only on training subjects; use subject-grouped validation within training. The small, ordered holdout may not represent all 109 subjects.

## API and limitations

`read_manifest(path)` validates the lists and runs. `load_run(root, subject, run)` returns `(raw, path)` as an MNE Raw object with annotations; close the raw when finished. For these runs T1 is left-fist imagery, T2 is right-fist imagery and T0 is rest. Epoching, filtering, artifact handling and classification are not performed here.

Syntax and split integrity were checked locally. With MNE 1.13.2, S001R04 loaded (64 channels, 160 Hz, 20,000 samples, T0/T1/T2). A synthetic audit logged missing files and an invalid EDF. The 50-subject audit is complete; this is not a complete data quality assessment.

A local audit of all 30 EDF files for the 10-subject split (S001-S010, runs 4, 8, and 12) returned 30 ok and 0 errors. A local audit of all 150 EDF files for the 50-subject split (S001-S050, runs 4, 8, and 12) returned 150 ok and 0 errors.