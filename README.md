# MotionSense privacy experiments

Code and results for the article on smartphone motion-sensor privacy:
re-identification, activity recognition and gender inference on the public
[MotionSense](https://github.com/mmalekzadeh/motion-sense) dataset, and two
defenses (sampling-rate reduction and noise addition).

## Files

| File | Description |
|---|---|
| `motionsense_experiments.py` | Runs all experiments and the statistical analysis |
| `results.json` | Results used in the article (accuracies, confidence intervals, per-participant results, paired tests, Defense Efficiency) |

The dataset is **not** included. The script downloads it automatically.

## Requirements

Python 3, `numpy`, `scipy`, `pandas`, `scikit-learn` and `git`.

```bash
pip install numpy scipy pandas scikit-learn
```

## Usage

```bash
python motionsense_experiments.py run       # 13 configurations x seeds 42-44, saves out/*.npz
python motionsense_experiments.py analyze   # statistics, bootstrap CI, DE -> results.json
```

`run` takes about 50 minutes on 2 CPU cores. It can be stopped and restarted:
finished configurations are skipped. The script clones
`mmalekzadeh/motion-sense` and unzips `A_DeviceMotion_data.zip` on the first run.

## Protocol (short)

- Data: 24 participants, 6 activities, iPhone 6s, 50 Hz.
- Windows of 2.56 s with 50% overlap; 16 channels x 11 features; Random Forest with 150 trees.
- **T1 (activity)** and **T2 (re-identification)**: train on trials 1-9, test on trials 11-16.
- **T3 (gender)**: 5-fold GroupKFold split by participant.
- **Rate reduction**: 50 Hz signal downsampled to 25, 10, 5 and 2 Hz.
- **Noise defense**: Gaussian noise with standard deviation k x (standard deviation of the same channel in the same session), added to the raw acc+gyro channels.
- Unit of analysis is the participant: cluster bootstrap (5000 resamples), paired Wilcoxon test, exact binomial test.

## Limitations

Results come from one public dataset (24 participants, one iPhone model, 50 Hz).
The Android 200 Hz limit was not measured directly. See the article for details.

## License

MIT
