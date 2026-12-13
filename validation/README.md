# SPVC validation scripts

These eight Python files reproduce the controlled simulation, CIFAR-10H reannotation analysis and revised validation figures. The scripts are byte-for-byte copies from the original validation archive. This bundle omits the datasets, result tables and manuscript drafts.

## Set up

Start in the extracted directory containing this README. The original runs used Python 3.12.14. The following commands use a macOS or Linux shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mplconfig"
```

## Quick checks without downloading data

```sh
python spvc_point2_validation/validate_spvc.py --mode check --out-dir verification
python spvc_reannotation_validation/run_validation.py --mode check
python spvc_reannotation_validation/verify_moments.py
```

The first two commands compare the Wilcoxon rank-sum and pooled t-test calculations with SciPy across 144 and 108 configurations per test, respectively. SciPy can issue a precision warning on nearly identical values in the synthetic checks. The last command checks six cases by exact enumeration.

## Controlled simulation

```sh
python spvc_point2_validation/validate_spvc.py --mode run
```

This uses generated data. The script writes tables, figures and a protocol to `spvc_point2_validation/results/`. Use `--mode summarize` to rebuild summaries and figures from a completed run.

## Independent reannotation with CIFAR-10H

Run this block from the directory containing this README. The download step needs network access. If you have the original archive, you can instead copy its entire `spvc_reannotation_validation/data/` directory into the corresponding location and skip the download.

```sh
(
  cd spvc_reannotation_validation || exit 1
  set -e
  python download_data.py
  python prepare_data.py
  python verify_moments.py
  python run_validation.py --mode main
  python run_validation.py --mode bootstrap
  python analyze_results.py
  python crossfit_diagnostic.py
  python revision_20261102/plot_revision.py
)
```

Keep `spvc_reannotation_validation/protocol.json` next to the scripts. The main analysis writes predictions and completion metadata to `results/` inside that directory. The worker bootstrap defaults to 200 replicates with 2,000 draws each. The aggregate analysis uses 5,000 cohort bootstrap replicates. The cross-fitting diagnostic is exploratory.

To regenerate only the two revised figures, place the original `summary.json` in `spvc_reannotation_validation/results/` and run the following command from the directory containing this README.

```sh
python spvc_reannotation_validation/revision_20261102/plot_revision.py
```

The plotting script checks for 403 eligible analyses in 32 cohorts and writes PNG and SVG files next to the script. Its intervals use the cohort bootstrap.

## Reference files

The `reference/` directory preserves the original simulation protocol, exploratory diagnostic design and download manifest for comparison. Reruns can overwrite outputs in the two study directories. The file `SHA256SUMS.txt` lists the checksums of all other files in this bundle. On macOS, use `shasum -a 256 -c SHA256SUMS.txt` from the directory containing this README to verify the files.
