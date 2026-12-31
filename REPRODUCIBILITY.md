# Reproduction scripts

The numerical library and simulation scripts retain the validated source
settings in `RELEASE_PROVENANCE.json`. This initial code-only release excludes
study datasets and reference outputs. The synthetic quick-start and regression
tests run with the installed package and do not need those files.

Library version 0.4 accepts any coding of the two labels, counts simulated label
sets with an empty group as not significant, and adds the Wilcoxon run for many
genes. The paper's analyses use True/False labels and had no empty group, so
their p-values are the same as with version 0.3.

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
python examples/reproduce_robustness.py
python examples/summarize_robustness.py
python examples/promote_primary.py
python examples/plot_paper.py output/primary --output output/primary/images
python examples/build_robustness_supplement.py
python examples/reproduce_allocation.py
python examples/reproduce_lorsi_range.py
```

The current primary results pool five runs of 10000 perturbations using seeds
42, 123, 2024, 2025, and 2026 (K=50000 per analysis). `reproduce_paper.py`
retains the initial K=1000, seed-42 reference run for regression verification.
`reproduce_robustness.py` produces the five runs, including nested prefixes
of K=1000 and 5000, centroid thresholds 0.6/0.7/0.8, and Wine Gaussian
widths 0.25/0.5/1.0. `promote_primary.py` pools the 26 primary combinations
and reruns the 103-rate MAINZ WRS sweep with K=50000 per rate. It verifies
input checksums, the 103000 initial sweep p-values, and direct SciPy checks.
The resulting `output/primary/summary.json`, p-value arrays, and figures
correspond to the updated primary analysis.

`reproduce_allocation.py` separates the number of centroid-based flips from
their allocation. It reads only the two cohort tables and writes these files to
`output/allocation/`:

- `class_average.csv`: the class-average column of Table 2, with intervals.
- `wrs_contrast.csv`: the terms of main-text Eq. 15.
- `lympho_means.csv`: mean Lympho of samples that can and cannot be flipped.
- `reassignment.csv`: SPVC under 10000 random reassignments of the flip
  probabilities within observed classes.

The class-average runs repeat the seeds and draws of `reproduce_robustness.py`.
The reassignment test uses NumPy's PCG64 generator with a fixed seed. Survival
labels are drawn in order of time, and NumPy's default sort can order tied times
differently on different processors. MAINZ log-rank SPVC can therefore differ by
a few thousandths between computers.

`reproduce_lorsi_range.py` gives the LoRSI ranges in the MAINZ section of the
paper. It reads only `MAINZ_pam50.csv`, tries every change of one, two and three
labels, and writes the smallest and largest log-rank p-values to
`output/lorsi/logrank_range.csv`. P-values are two-sided, as in the paper, and
one-sided, as in Galili et al. (2021). The result does not depend on random
numbers. SPV for the same test under uniform 3% flips is the `spv` value of
`MAINZ_uniform_logrank` in `output/robustness/pooled.csv`, at `K_per_seed` 10000.

The simulations use NumPy's legacy MT19937 generator in N-by-1000 blocks.
The sweep uses a separate generator for each seed, discards three initial
blocks, then draws for all rates within each of ten blocks. Its first block
at seed 42 reproduces the initial sweep exactly. All-success SPVC estimates
mean 50000/50000 simulated outcomes, with a 95% Wilson interval approximately
[0.99992, 1]; they do not establish certainty under the perturbation model.

SPVC includes equality at the significance threshold. SPV uses the inverse
empirical CDF without interpolation. Model selection remains the user's choice.

For notebooks, install `requirements.txt` and use `examples/` as the working
directory. The current numerical library is installed from source; historical
wheel files are not required.
