# Bayesian Neural Networks and Probabilistic Deep Learning

A short course (about 2 hours of lecture + 1 hour of hands-on) by **Rishikesh Yadav**
(School of Mathematical and Statistical Sciences, IIT Mandi). Teaching assistant: **Vedant Vibhor**.

> **Prerequisite.** Participants without Python experience should first take the short course
> **[Introduction to Python for Data Science, Machine & Deep Learning](https://github.com/yadavrishikesh/Python-for-DS-ML-DL)**
> (slides + one Colab notebook). This course reads NumPy, Keras and TensorFlow code without explaining the syntax.
> Basic probability and the idea of linear regression help; we recap Bayesian statistics and neural networks.

Everything runs in the browser in **Google Colab**: click the badge below, then *Runtime → Run all*.

## Slides

[**Slides (PDF)**](slides/BNN-for-Probabilistic-DL.pdf)

| min | Part |
|---|---|
| 0–12 | 1. Why should a network say "I don't know"? Over-confidence, calibration |
| 12–20 | 2. ML/DL workflows through a statistician's eyes: losses are likelihoods, regularisers are priors |
| 20–40 | 3. Bayesian statistics: Bayes' theorem, prior, likelihood, posterior, predictive; Bayesian linear regression |
| 40–55 | 4. Neural networks: components, the MLP, the general training strategy |
| 55–75 | 5. Bayesian neural networks: motivation, priors on weights, posterior inference |
| 75–90 | 6. Uncertainty: aleatoric vs epistemic, predictive uncertainty, calibration, scoring rules, decisions |
| 90–110 | 7. Inference: MCMC (HMC), variational inference (Bayes by Backprop), Laplace, SWAG, MC dropout, deep ensembles |
| 110–120 | 8. Ecosystem (TensorFlow Probability, Pyro, NumPyro, PyMC, Stan) and case studies (climate, finance, environment) |

## Hands-on lab (1 hour): one Colab notebook

All three labs are in **one** notebook, [`notebooks/BNN_Course_All_Labs.ipynb`](notebooks/BNN_Course_All_Labs.ipynb).
Each part starts with a large coloured banner; use Colab's table of contents (☰) to jump between parts.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/BNN-for-Probabilistic-DL/blob/main/notebooks/BNN_Course_All_Labs.ipynb)

| Part | What you do | Time |
|---|---|---|
| 1 · From Bayes' theorem to over-confident neural networks | Bayes with TensorFlow Probability; Bayesian linear regression; an over-confident network; deep ensemble; MC dropout | 20 min |
| 2 · A Bayesian neural network, two ways | prior predictive; MAP; variational inference (Bayes by Backprop); Hamiltonian Monte Carlo with 4 chains and R-hat; aleatoric vs epistemic; calibration | 30 min |
| 3 · Case studies: climate and finance | Mauna Loa CO₂ forecasting with a probabilistic deep ensemble; 99% Value-at-Risk with a Kupiec test | 10 min + homework |

Run time on a laptop CPU: about 3–4 minutes for the whole notebook (a Colab CPU runtime is similar or a little slower; no GPU needed).
The notebook uses TensorFlow, Keras and TensorFlow Probability (pre-installed on Colab; each part installs TFP if missing).
The BNN code uses plain TensorFlow with `tfp.distributions` and `tfp.mcmc`, so it works with Keras 3
(it does not use `tfp.layers`, which needs the legacy `tf_keras` package).

## Running locally instead of Colab

```bash
conda env create -f environment.yml
conda activate bnn-course
jupyter lab
```

## Repository layout

```
slides/        the lecture slides (PDF)
notebooks/     the Colab notebook (BNN_Course_All_Labs.ipynb)
notebooks/src  the three labs as plain Python scripts (percent format) + build_notebooks.py
```

To rebuild the notebook: `python notebooks/src/build_notebooks.py` (scripts → one notebook).

## Data

* CO₂: weekly atmospheric CO₂ at Mauna Loa, 1958–2001, as shipped with `statsmodels` (`sm.datasets.co2`).
* Finance: returns are **simulated** from a GARCH(1,1) model with Student-t shocks, so the notebook runs offline and the
  true Value-at-Risk is known.
* Toy regression data are simulated in the notebook.

## Key references

Blundell et al. (2015) [arXiv:1505.05424](https://arxiv.org/abs/1505.05424) ·
Gal & Ghahramani (2016) [arXiv:1506.02142](https://arxiv.org/abs/1506.02142) ·
Lakshminarayanan et al. (2017) [arXiv:1612.01474](https://arxiv.org/abs/1612.01474) ·
Kendall & Gal (2017) [arXiv:1703.04977](https://arxiv.org/abs/1703.04977) ·
Wilson & Izmailov (2020) [arXiv:2002.08791](https://arxiv.org/abs/2002.08791) ·
Izmailov et al. (2021) [arXiv:2104.14421](https://arxiv.org/abs/2104.14421) ·
Jospin et al. (2022) tutorial [arXiv:2007.06823](https://arxiv.org/abs/2007.06823) ·
Neal (1996), *Bayesian Learning for Neural Networks*.
