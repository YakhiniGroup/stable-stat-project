# Reproduction scripts

The numerical library and simulation scripts retain the validated source
settings in `RELEASE_PROVENANCE.json`. This initial code-only release excludes
study datasets and reference outputs. The synthetic quick-start and regression
tests run with the installed package and do not need those files.

## Study inputs

To run the study scripts, place the corresponding processed inputs under
`examples/data/`: `MAINZ_pam50.csv`, `Micma_pam50.csv`,
`MAINZ_pam50_gene_list.csv`, `Micma_pam50_gene_list.csv`, and `wine_data.csv`.
The PAM50 gene lists are headerless. Cohort tables provide normalized expression,
PAM50 labels, Lympho, and centroid distances; MAINZ also provides time and event.
Notebook examples additionally use class-mean and sample-info CSVs.

The release does not reconstruct raw-assay preprocessing. Study inputs and saved
verification artifacts will require a separate authorized data release.

After supplying the inputs, run from the repository root:

```sh
python examples/reproduce_paper.py --output output/paper
python examples/plot_paper.py output/paper --output output/paper/images
python examples/reproduce_robustness.py
python examples/summarize_robustness.py
python examples/build_robustness_supplement.py
```

The primary run uses K=1000, seed 42, and NumPy MT19937. The supplementary run
uses seeds 42, 123, 2024, 2025, and 2026 with nested K=1000, 5000, and 10000,
centroid thresholds 0.6/0.7/0.8, and Wine Gaussian widths 0.25/0.5/1.0. It assesses
Monte Carlo variability and sensitivity to illustrative model parameters.
SPVC includes equality at the significance threshold. SPV uses the inverse
empirical CDF without interpolation. Model selection remains the user's choice.

For notebooks, install `requirements.txt` and use `examples/` as the working
directory. The current numerical library is installed from source; historical
wheel files are not required.
