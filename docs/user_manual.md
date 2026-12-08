# User Manual

## Energy-Aware Early Stopping for Fashion-MNIST

This manual explains how to set up the project, run its training methods, and
interpret the outputs. The software compares fixed-length training, validation
loss early stopping, and Energy-Aware Early Stopping (EAES) using a small CNN
trained on Fashion-MNIST.

## Requirements

- Windows 10 or later
- Python and pip
- Internet access for the first Fashion-MNIST download
- Enough disk space for the dataset, Python packages, and run outputs

Training is configured to run on CPU. CodeCarbon estimates energy use and
CO2-equivalent emissions; it does not replace a physical electricity meter.

## Setup

Open PowerShell in the project directory:

```powershell
cd C:\path\to\energy_aware_early_stopping
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, either allow script activation according to
your organization's policy or invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Prepare and check the project

The training runner downloads Fashion-MNIST automatically when needed. To
download it and verify the split sizes explicitly, run:

```powershell
python dataset.py
```

Expected counts are 50,000 training images, 10,000 validation images, and
10,000 test images. The project uses 28-by-28 grayscale images in 10 classes.
The training/validation split is fixed (seed 42); the training shuffle uses the
selected experiment seed.

To check the CNN output shape:

```powershell
python model.py
```

The expected output shape is `(1, 10)`.

## Run a training method

Each normal run can take several minutes. Results are saved in a new,
timestamped subdirectory under `results`; existing run files are not
overwritten. The example commands below use separate result folders to avoid
mixing reruns with the supplied experiment records.

### Fixed training

Trains for up to 30 epochs and evaluates the final epoch's weights:

```powershell
python train.py --method fixed --seed 42 --results-dir results/manual_runs
```

### Standard early stopping

Stops after three consecutive epochs without a lower validation loss by
default. The test score uses the checkpoint with the lowest validation loss
(ties keep the earlier epoch).

```powershell
python train.py --method standard --patience 3 --seed 42 --results-dir results/manual_runs
```

### Energy-Aware Early Stopping

EAES uses validation-accuracy improvement per watt-hour and requires an
explicit threshold in percentage points per Wh:

```powershell
python train.py --method eaes --eaes-threshold 3 --seed 42 --results-dir results/manual_runs
```

The experiment values used in the initial comparison were 1, 3, and 5. EAES
requires at least five epochs and stops when the score is below the selected
threshold for three consecutive eligible epochs. Its reported test accuracy
comes from the checkpoint with the lowest validation loss (ties keep the
earlier epoch).

To run all 15 conditions from the initial study (five methods/settings and
seeds 42, 43, and 44), execute:

```powershell
foreach ($seed in 42, 43, 44) {
    python train.py --method fixed --seed $seed --results-dir results/reproduction_runs
    python train.py --method standard --patience 3 --seed $seed --results-dir results/reproduction_runs
    foreach ($threshold in 1, 3, 5) {
        python train.py --method eaes --eaes-threshold $threshold --seed $seed --results-dir results/reproduction_runs
    }
}
```

Run experiments on the same machine and avoid heavy background workloads when
comparing energy and runtime. Thresholds for the initial study were chosen
using preliminary seed-42 behavior; that seed also appears in the reported
comparison. Treat those comparisons as exploratory rather than as an
independent evaluation of threshold selection.

## Smoke test

The smoke-test option uses a tiny synthetic dataset for one epoch. It checks
the training and output-writing path only; its results are not Fashion-MNIST
research results and must not be included in the comparison.

```powershell
python train.py --method fixed --smoke-test --results-dir results/smoke_tests
python train.py --method standard --smoke-test --results-dir results/smoke_tests
python train.py --method eaes --eaes-threshold 0.1 --smoke-test --results-dir results/smoke_tests
```

Smoke-test runs have a `smoke_` prefix in their output directory name.

## Analyze results

After collecting the experiment runs, generate run-level and method-level
summaries and charts:

```powershell
python analyze_results.py
```

The analysis is written to `results/analysis/`:

- `run_summary.csv` lists every detected run, its validity/review status, and
  any exclusion reason.
- `method_comparison.csv` reports method means, sample standard deviations,
  and energy savings relative to fixed and standard training.
- PNG files compare energy, accuracy, runtime, and completed epochs.

The aggregate comparison for a separate full rerun can be written to its own
folder with:

```powershell
python analyze_results.py --results-dir results/reproduction_runs --output-dir results/reproduction_analysis
```

The comparison expects exactly one valid run for each of seeds 42, 43, and 44
for every method/threshold. Duplicate method/seed runs or missing seeds are
flagged rather than silently pooled. If you rerun a condition into the same
results directory, review `run_summary.csv`; do not assume the comparison
included the intended run.

The analyzer also flags unusually large epoch time or energy readings for
review. An outlier remains listed in `run_summary.csv`, but is excluded from
aggregates. Inspect the reason and source run before interpreting a summary.

The earlier Phase 1 graphs can be regenerated with:

```powershell
python plot_results.py
```

That script reads the preserved `results/history.csv` from the original
three-epoch run; it does not plot the later multi-run comparison.

## Output files

Each experiment directory contains:

- `history.csv`: per-epoch training/validation metrics, duration, energy,
  emissions, EAES score fields (when applicable), stopping reason, and final
  test accuracy.
- `summary.json`: run configuration, aggregate measurements, checkpoint
  selection, stopping reason, and measurement-completeness indicators.
- `model.pth`: saved model weights for the selected checkpoint.

The dataset is stored under `data/`. The experiment outputs and the aggregate
analysis are stored under `results/`. Do not edit or remove run data before
re-running the analyzer if you need to preserve the audit trail.

## Interpreting measurements and limitations

- Energy and CO2e are CodeCarbon estimates. Background activity and machine
  configuration can affect them; no physical power meter was used in the
  reported study.
- The initial comparison covers one dataset, one CNN, one CPU environment, and
  three seeds. It does not establish that EAES will generalize to other
  datasets, architectures, or hardware.
- In the initial comparison, EAES threshold 5 had the lowest mean estimated
  energy among the tested settings. Threshold 1 used more energy than standard
  early stopping on average, so EAES is not guaranteed to outperform the
  standard baseline.
- One anomalous low-threshold seed-42 attempt is retained and marked for review
  in the run summary; it is excluded from the reported aggregate, which uses
  the valid rerun.
- The measured energy boundary covers each epoch's training pass, validation
  pass, and CodeCarbon start/stop. Checkpoint saving and final test evaluation
  are outside that boundary.

For the algorithm details and the research context, see
[`eaes_design.md`](eaes_design.md) and [`research_notes.md`](research_notes.md).
