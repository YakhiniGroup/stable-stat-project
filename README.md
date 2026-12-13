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

The [SPVC validation guide](validation/README.md) covers the controlled
simulation and the CIFAR-10H reannotation study. These scripts use a separate
Python 3.12 environment and include a data download step for CIFAR-10H.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for analysis scripts and required
external inputs. This initial code-only release does not contain study datasets,
reference arrays, manuscript files, or private development history.

Contact: bgalili@runi.ac.il. The original author-provided license is preserved
in [LICENSE](LICENSE).
