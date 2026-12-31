# Stable Statistics

Stochastic label-perturbation analysis with user-supplied statistical tests and
sample-specific probabilities of independent binary label flips.

By Saar Buchnik, Zohar Yakhini, and Ben Galili.

## Install and run

Use Python 3.11 for the pinned analysis environment:

```sh
git clone https://github.com/YakhiniGroup/stable-stat-project.git
cd stable-stat-project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python -m pip install -e ./stable_statistics_lib
python examples/quickstart.py
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\activate`.

The quick-start uses generated synthetic observations. Replace its probability
vector with your own sample-aligned probabilities. SPVC(tau) is the fraction of
simulated p-values at or below tau. SPV(delta) is the inverse empirical quantile
at 1-delta. These are conditional sensitivity summaries, not probabilities that
a hypothesis is true or that a future study will replicate the result.

Built-in wrappers support Wilcoxon/Mann–Whitney, the equal-variance t-test, and
log-rank with censoring. Custom tests are accepted through `StatTestWrapper`.
The centroid and Wine constructions in the analysis scripts are illustrative
input models; users select their own probability models.

The two labels can have any coding, such as 0/1, 1/2, True/False or text. If a
simulated change leaves one group empty, there is no test: the draw counts as not
significant (p = 1), and a warning gives the number of such draws.

The [SPVC validation guide](validation/README.md) covers the controlled
simulation and the CIFAR-10H reannotation study. These scripts use a separate
Python 3.12 environment and include a data download step for CIFAR-10H.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for analysis scripts and required
external inputs. This initial code-only release does not contain study datasets,
reference arrays, manuscript files, or private development history.

## Many genes at once

`stable_wilcoxon_all_features` runs the Wilcoxon test for every column of a
samples-by-genes table, with the same simulated labels for all genes:

```python
import numpy as np
from stable_statistics.all_features import stable_wilcoxon_all_features
from stable_statistics.labels_modifier import ProbabilityPerSampleLabelsModifier

np.random.seed(42)
perturbed = ProbabilityPerSampleLabelsModifier(probabilities).modify_labels(labels, 10000)
table = stable_wilcoxon_all_features(expression, perturbed, labels, tau=0.05, delta=0.05)
```

The result has one row per gene with the original p-value, SPVC(tau) and
SPV(delta). They are the values that `StableStats` gives for each gene with these
labels. For 20,000 genes, 200 samples and 10,000 simulations, the run takes about
5 seconds on two cores. `tau` is compared with unadjusted p-values, so with many
genes choose it to match your multiple-testing threshold.

## Contact and license

Contact: bgalili@runi.ac.il. The original author-provided license is preserved
in [LICENSE](LICENSE).
