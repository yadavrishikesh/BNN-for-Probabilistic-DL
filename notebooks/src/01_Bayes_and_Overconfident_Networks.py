# %% [markdown]
# # Lab 1 · From Bayes' theorem to over-confident neural networks
# **Short course: Bayesian Neural Networks and Probabilistic Deep Learning** — Rishikesh Yadav (IIT Mandi), TA: Vedant Vibhor
#
# **Prerequisite:** the short course *Introduction to Python for Data Science, Machine & Deep Learning*
# (<https://github.com/yadavrishikesh/Python-for-DS-ML-DL>). We assume you can read NumPy, Matplotlib and Keras code.
#
# | Notebook | Topic | Time |
# |---|---|---|
# | **01 (this one)** | Bayes with TensorFlow Probability; Bayesian linear regression; why a plain network is over-confident; deep ensembles and MC dropout | 20 min |
# | 02 | a Bayesian neural network with **variational inference** and with **Hamiltonian Monte Carlo**; aleatoric vs epistemic uncertainty; calibration | 30 min |
# | 03 | case studies: CO$_2$ forecasting (climate) and Value-at-Risk (finance) | 10 min + homework |
#
# **Notation (same as the slides).** Data $\mathcal D=\{(x_i,y_i)\}_{i=1}^n$; network $f_{\mathbf w}(x)$ with weights $\mathbf w$;
# prior $p(\mathbf w)$; likelihood $p(\mathcal D\mid\mathbf w)$; posterior $p(\mathbf w\mid\mathcal D)\propto p(\mathcal D\mid\mathbf w)\,p(\mathbf w)$;
# predictive $p(y^\*\mid x^\*,\mathcal D)=\int p(y^\*\mid x^\*,\mathbf w)\,p(\mathbf w\mid\mathcal D)\,d\mathbf w$.

# %%
import subprocess, sys, importlib.util
if importlib.util.find_spec("tensorflow_probability") is None:        # Colab normally has it
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow-probability[tf]"])

# %%
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
import tensorflow_probability as tfp
tfd = tfp.distributions

SEED = 2026
rng = np.random.default_rng(SEED); tf.random.set_seed(SEED); keras.utils.set_random_seed(SEED)
plt.rcParams.update({"figure.figsize": (7, 3.6), "axes.spines.top": False, "axes.spines.right": False})
print("tensorflow", tf.__version__, "| keras", keras.__version__, "| tfp", tfp.__version__)

# %% [markdown]
# ## 1. Bayes' theorem with TensorFlow Probability
# **Is the canteen chai hot?** Let $\theta$ = probability that a cup is hot. Before tasting we know little:
# prior $\theta\sim\text{Beta}(2,2)$. We taste $n=10$ cups and $k=7$ are hot: binomial likelihood. The posterior is
# again a Beta (the prior is *conjugate*):
# $$p(\theta\mid k)\propto \underbrace{\theta^{k}(1-\theta)^{n-k}}_{\text{likelihood}}\;\underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}}
# \;\Rightarrow\;\theta\mid k\sim\text{Beta}(a+k,\;b+n-k).$$

# %%
a, b, n, k = 2.0, 2.0, 10, 7
theta = np.linspace(0.001, 0.999, 400).astype("float32")
prior = tfd.Beta(a, b)
posterior = tfd.Beta(a + k, b + n - k)
lik = tfd.Binomial(total_count=n, probs=theta).prob(float(k)).numpy()

plt.plot(theta, prior.prob(theta), label="prior Beta(2, 2)", color="tab:gray")
plt.plot(theta, lik / (lik.sum() * (theta[1] - theta[0])), label="likelihood (rescaled)", color="tab:orange", ls="--")
plt.plot(theta, posterior.prob(theta), label=f"posterior Beta({a+k:.0f}, {b+n-k:.0f})", color="tab:blue", lw=2)
plt.xlabel(r"$\theta$ = P(hot chai)"); plt.legend(); plt.title("Posterior = compromise between prior and data"); plt.show()
print("posterior mean %.3f, 95%% credible interval %s" % (posterior.mean(), np.round(posterior.quantile([0.025, 0.975]).numpy(), 3)))

# %%
print(theta)

# %% [markdown]
# **Posterior predictive.** Probability that the *next* cup is hot: average $\theta$ over the posterior,
# $P(\text{hot})=\mathbb E[\theta\mid k]=(a+k)/(a+b+n)$. The same integral, over millions of weights, is what a Bayesian
# neural network has to compute. With 1,000 more cups, the posterior narrows: data overwhelm the prior.

# %%
print("P(next cup hot) =", round(float(posterior.mean()), 3))
for n_big in [10, 100, 1000]:
    post = tfd.Beta(a + 0.7 * n_big, b + 0.3 * n_big)
    print(f"n = {n_big:5d}: posterior sd of theta = {float(post.stddev()):.4f}")

# %% [markdown]
# ## 2. Bayesian linear regression: uncertainty about a *function*
# Model $y=\mathbf w^\top\boldsymbol\phi(x)+\varepsilon$, $\varepsilon\sim N(0,\sigma^2)$, prior $\mathbf w\sim N(\mathbf 0,\alpha^{-1}I)$,
# with features $\boldsymbol\phi(x)=(1,x,x^2,x^3)$. The posterior is Gaussian, $N(\mathbf m,S)$ with
# $S^{-1}=\alpha I+\sigma^{-2}\Phi^\top\Phi$ and $\mathbf m=\sigma^{-2}S\Phi^\top\mathbf y$. Each draw of $\mathbf w$ is a whole curve.
# Note the **MAP** estimate $\mathbf m$ is exactly **ridge regression** with penalty $\lambda=\alpha\sigma^2$.

# %%
def phi(x):
    return np.stack([np.ones_like(x), x, x**2, x**3], axis=1)

x_lin = np.concatenate([rng.uniform(-3, -1, 8), rng.uniform(1.5, 2.5, 6)])
f_lin = lambda x: 0.5 * x + 0.3 * np.sin(2 * x)
sigma, alpha = 0.3, 1.0
y_lin = f_lin(x_lin) + rng.normal(0, sigma, x_lin.size)

Phi = phi(x_lin)
S = np.linalg.inv(alpha * np.eye(4) + Phi.T @ Phi / sigma**2)
m = S @ Phi.T @ y_lin / sigma**2
xg = np.linspace(-4, 4, 300); Pg = phi(xg)
w_draws = rng.multivariate_normal(m, S, size=30)
pred_mean = Pg @ m
pred_sd = np.sqrt(np.einsum("ij,jk,ik->i", Pg, S, Pg) + sigma**2)   # epistemic + noise

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].plot(xg, Pg @ w_draws.T, color="tab:blue", alpha=0.25, lw=1)
ax[0].scatter(x_lin, y_lin, color="k", zorder=3); ax[0].set_ylim(-4, 4); ax[0].set_title("30 posterior draws: 30 plausible curves")
ax[1].fill_between(xg, pred_mean - 2 * pred_sd, pred_mean + 2 * pred_sd, alpha=0.25, label="±2 sd predictive")
ax[1].plot(xg, pred_mean, label="posterior mean (= ridge fit)"); ax[1].scatter(x_lin, y_lin, color="k", zorder=3)
ax[1].plot(xg, f_lin(xg), "k--", lw=1, label="truth"); ax[1].set_ylim(-4, 4); ax[1].legend(fontsize=8)
ax[1].set_title("Uncertainty grows in the gap and outside the data"); plt.show()

# %% [markdown]
# ## 3. A toy problem for the rest of the course
# One input, a smooth signal, noise sd $0.15$, and **two clusters of data with a gap** in between. Test points cover the
# whole range $[-6,6]$, including the gap and the outside, where a model should say "*I don't know*".

# %%
def make_data(n=160, seed=SEED):
    r = np.random.default_rng(seed)
    x = np.concatenate([r.uniform(-4.0, -1.0, n // 2), r.uniform(1.5, 4.0, n // 2)])
    y = np.sin(1.2 * x) + 0.25 * x + r.normal(0, 0.15, x.size)
    return x.astype("float32")[:, None], y.astype("float32")[:, None]

truth = lambda x: np.sin(1.2 * x) + 0.25 * x
x_tr, y_tr = make_data()
x_grid = np.linspace(-6, 6, 400, dtype="float32")[:, None]

plt.scatter(x_tr, y_tr, s=10, color="k"); plt.plot(x_grid, truth(x_grid), "k--", lw=1)
plt.axvspan(-1, 1.5, color="tab:orange", alpha=0.1); plt.text(0.25, -1.6, "gap", ha="center")
plt.title("Training data: two clusters"); plt.show()

# %% [markdown]
# ## 4. A plain neural network: one answer, no doubt
# A standard MLP trained with mean squared error gives a single curve. The best it can do for uncertainty is a band of
# $\pm2\hat\sigma$ from the residual sd: the **same width everywhere**, in the gap and far outside the data alike.

# %%
def make_mlp(dropout=0.0, width=64, spread_init=False):
    """2 hidden ReLU layers. spread_init: wider random first layer, so the ReLU 'kinks' start at different places."""
    k1 = (dict(kernel_initializer=keras.initializers.RandomNormal(stddev=1.0),
               bias_initializer=keras.initializers.RandomNormal(stddev=2.0)) if spread_init else {})
    layers = [keras.Input(shape=(1,)), keras.layers.Dense(width, activation="relu", **k1)]
    if dropout > 0:
        layers += [keras.layers.Dropout(dropout)]
    layers += [keras.layers.Dense(width, activation="relu")]
    if dropout > 0:
        layers += [keras.layers.Dropout(dropout)]
    layers += [keras.layers.Dense(1)]
    return keras.Sequential(layers)

def fit_mlp(seed, dropout=0.0, epochs=300, bootstrap=False, spread_init=False):
    keras.utils.set_random_seed(seed)
    net = make_mlp(dropout, spread_init=spread_init)
    net.compile(optimizer=keras.optimizers.Adam(0.005), loss="mse")
    idx = np.random.default_rng(seed).integers(0, len(x_tr), len(x_tr)) if bootstrap else np.arange(len(x_tr))
    net.fit(x_tr[idx], y_tr[idx], epochs=epochs, batch_size=32, verbose=0)
    return net

def band_plot(ax, mu, sd, title, color="tab:blue"):
    ax.fill_between(x_grid[:, 0], mu - 2 * sd, mu + 2 * sd, color=color, alpha=0.25, label="±2 sd")
    ax.plot(x_grid[:, 0], mu, color=color, label="predictive mean")
    ax.scatter(x_tr, y_tr, s=6, color="k"); ax.plot(x_grid, truth(x_grid), "k--", lw=1)
    ax.set_ylim(-4, 4); ax.set_title(title)

net = fit_mlp(0)
mu_one = net.predict(x_grid, verbose=0)[:, 0]
sig_one = float(np.std(y_tr[:, 0] - net.predict(x_tr, verbose=0)[:, 0]))
fig, ax = plt.subplots(figsize=(7, 3.6))
band_plot(ax, mu_one, np.full_like(mu_one, sig_one), f"One network: ±2σ̂ band (σ̂ = {sig_one:.3f}), equally sure everywhere")
plt.show()

# %% [markdown]
# ## 5. Deep ensembles: the simplest strong baseline
# Train $M$ networks and treat them as samples from (an approximation to) the posterior \[Lakshminarayanan et al., 2017\].
# The **spread** between members estimates epistemic uncertainty. On small problems, random initialisation alone often gives
# too little diversity (the members find almost the same function), so we also train each member on a **bootstrap**
# resample of the data (bagging) and widen the first layer's random initialisation.
# Predictive variance = spread of the members$^2$ + noise variance.

# %%
M = 6
ensemble = [fit_mlp(s, bootstrap=True, spread_init=True) for s in range(M)]
P_ens = np.stack([m.predict(x_grid, verbose=0)[:, 0] for m in ensemble])          # (M, grid)
resid_sd = float(np.mean([np.std(y_tr[:, 0] - m.predict(x_tr, verbose=0)[:, 0]) for m in ensemble]))
mu_ens, sd_epi = P_ens.mean(0), P_ens.std(0)
sd_tot = np.sqrt(sd_epi**2 + resid_sd**2)
print(f"estimated noise sd {resid_sd:.3f} (truth 0.15)")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].plot(x_grid, P_ens.T, color="tab:blue", alpha=0.6, lw=1); ax[0].scatter(x_tr, y_tr, s=6, color="k")
ax[0].set_ylim(-4, 4); ax[0].set_title(f"{M} ensemble members: agree on the data, disagree elsewhere")
band_plot(ax[1], mu_ens, sd_tot, "Deep ensemble: mean ± 2 sd"); plt.show()

# %% [markdown]
# ## 6. MC dropout: an ensemble for the price of one network
# Train with dropout, and **keep dropout switched on at prediction time** (`training=True`). Each forward pass drops a
# different random set of units: a different "thinned" network. Gal & Ghahramani (2016) showed this is approximate
# variational inference for a particular BNN. Cheap, but the width of the band depends heavily on the dropout rate
# (which is rarely tuned for uncertainty), and the band is often too narrow far from the data.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for a_, rate in zip(ax, [0.1, 0.3]):
    net_do = fit_mlp(100, dropout=rate, epochs=400)
    T = 100
    P_do = np.stack([net_do(x_grid, training=True).numpy()[:, 0] for _ in range(T)])
    band_plot(a_, P_do.mean(0), np.sqrt(P_do.var(0) + resid_sd**2), f"MC dropout, rate {rate}: {T} stochastic passes", color="tab:green")
plt.show()

# %% [markdown]
# ### What did we learn?
# * Bayes = prior × likelihood → posterior → **predictive** (average over what we don't know).
# * With a linear model the integral is exact. With a neural network it is not: the posterior over thousands of weights has
#   no closed form. Ensembles and MC dropout are cheap **approximations**; notebook 02 does it "properly" with
#   variational inference and Hamiltonian Monte Carlo.
# * A single network trained by least squares carries **no** epistemic uncertainty: same confidence in the gap as on the data.
#
# ## ✍️ Exercises (about 4 minutes)
# **E1.** In section 1, use a strong prior `Beta(20, 20)` ("chai is hot half the time, I'm sure"). How far does the
# posterior mean move with 7 of 10 hot cups? And with 700 of 1,000?
#
# **E2.** In section 2, set `alpha = 100` (a very strong prior pulling weights to 0). What happens to the posterior curves?
# Which classical method is this the Bayesian version of?
#
# <details><summary><b>Show solution</b></summary>
#
# **E1.** `tfd.Beta(20 + 7, 20 + 3).mean()` = 0.54: the strong prior dominates 10 observations. With 700/1000:
# `tfd.Beta(720, 320).mean()` = 0.69, close to the data's 0.70: enough data overwhelm any reasonable prior.
#
# **E2.** All curves shrink towards $y=0$ and the band narrows: a strong prior = strong **ridge** penalty
# ($\lambda=\alpha\sigma^2$). In networks the same idea is called **weight decay**.
# </details>

# %%
print("E1:", round(float(tfd.Beta(27.0, 23.0).mean()), 3), round(float(tfd.Beta(720.0, 320.0).mean()), 3))
