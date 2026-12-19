# %% [markdown]
# # Lab 2 · A Bayesian neural network, two ways: variational inference and Hamiltonian Monte Carlo
# **Short course: Bayesian Neural Networks and Probabilistic Deep Learning** — Rishikesh Yadav (IIT Mandi)
#
# ≈ 30 minutes. We build one small BNN by hand with **TensorFlow Probability** and fit it in two ways:
#
# 1. **Prior predictive**: what functions does a prior on the weights imply?
# 2. **MAP**: the usual (regularised) network, a single point $\hat{\mathbf w}$.
# 3. **Variational inference** (*Bayes by Backprop*): fit $q_{\boldsymbol\lambda}(\mathbf w)\approx p(\mathbf w\mid\mathcal D)$ by maximising the ELBO.
# 4. **Hamiltonian Monte Carlo**: draw samples from $p(\mathbf w\mid\mathcal D)$ itself; check convergence.
# 5. **Aleatoric vs epistemic** uncertainty with a heteroscedastic BNN.
# 6. **Calibration**: do 90% intervals contain 90% of new data?
#
# Everything uses plain TensorFlow + `tfp.distributions` / `tfp.mcmc`, so it works with any Keras version.
# Runs in about 2–3 minutes on a Colab CPU.

# %%
import subprocess, sys, importlib.util
if importlib.util.find_spec("tensorflow_probability") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow-probability[tf]"])

# %%
import os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_probability as tfp
tfd, tfb = tfp.distributions, tfp.bijectors

SEED = 2026
rng = np.random.default_rng(SEED); tf.random.set_seed(SEED)
plt.rcParams.update({"figure.figsize": (7, 3.6), "axes.spines.top": False, "axes.spines.right": False})
print("tensorflow", tf.__version__, "| tfp", tfp.__version__)

# %% [markdown]
# ## 0. Data (same toy problem as notebook 01)
# Two clusters with a gap; noise sd $0.15$. A test set covers $[-6,6]$.

# %%
truth = lambda x: np.sin(1.2 * x) + 0.25 * x

def make_data(n=160, seed=SEED):
    r = np.random.default_rng(seed)
    x = np.concatenate([r.uniform(-4.0, -1.0, n // 2), r.uniform(1.5, 4.0, n // 2)])
    y = truth(x) + r.normal(0, 0.15, x.size)
    return x.astype("float32")[:, None], y.astype("float32")[:, None]

x_tr, y_tr = make_data()
x_grid = np.linspace(-6, 6, 300, dtype="float32")[:, None]
x_te = rng.uniform(-6, 6, 2000).astype("float32")[:, None]
y_te = (truth(x_te) + rng.normal(0, 0.15, x_te.shape)).astype("float32")
in_range = ((x_te[:, 0] > -4) & (x_te[:, 0] < -1)) | ((x_te[:, 0] > 1.5) & (x_te[:, 0] < 4))
print(x_tr.shape, "training points;", x_te.shape[0], "test points,", in_range.sum(), "of them inside the data range")

# %% [markdown]
# ## 1. The network as a function of its weights
# An MLP $1\to20\to20\to1$ with ReLU activations: $481$ weights. We write it so that the weights can carry a leading
# **sample dimension** $S$: then one call evaluates $S$ networks at once (needed for VI, HMC chains and predictions).

# %%
H = 20
ACT = tf.nn.relu          # try tf.tanh: bounded activations flatten out away from the data
SHAPES = [(1, H), (H,), (H, H), (H,), (H, 1), (1,)]
N_PARAMS = sum(int(np.prod(s)) for s in SHAPES)
print("number of weights:", N_PARAMS)

def forward(ws, x):
    """ws: list of 6 tensors, each with a leading sample dim S. x: (N, 1). Returns (S, N)."""
    W1, b1, W2, b2, W3, b3 = ws
    h = ACT(tf.einsum("nd,sdh->snh", x, W1) + b1[:, None, :])
    h = ACT(tf.einsum("snh,shk->snk", h, W2) + b2[:, None, :])
    return (tf.einsum("snh,sho->sno", h, W3) + b3[:, None, :])[..., 0]

# %% [markdown]
# ## 2. Prior predictive: what does a prior on weights mean?
# Put independent $N(0,s^2)$ priors on all weights and draw functions $f_{\mathbf w}(x)$. The prior on weights is
# hard to interpret directly; the **functions** it implies are not. Small $s$ gives nearly flat functions, large $s$ wild ones
# (with ReLU the scale multiplies through the layers, roughly $s^3$ here). We use $s=1$ below.
# Neal (1996) showed that as the width grows, this prior converges to a **Gaussian process**.

# %%
def sample_prior(scale, S):
    return [scale * tf.random.normal((S,) + s, seed=None) for s in SHAPES]

fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
for a, s in zip(ax, [0.5, 1.0, 2.0]):
    f = forward(sample_prior(s, 12), x_grid).numpy()
    a.plot(x_grid, f.T, lw=1, alpha=0.8); a.set_title(f"prior N(0, {s}²) on every weight"); a.set_ylim(-6, 6)
plt.show()

# %% [markdown]
# ## 3. The model: prior × likelihood
# $$\mathbf w\sim N(\mathbf 0, I),\qquad \log\sigma\sim N(\log 0.1,\,1),\qquad y_i\mid x_i,\mathbf w,\sigma\sim N\big(f_{\mathbf w}(x_i),\sigma^2\big).$$
# `log_posterior` returns $\log p(\mathbf w,\sigma)+\log p(\mathcal D\mid\mathbf w,\sigma)$ up to a constant, one value per sample.

# %%
PRIOR_W = tfd.Normal(0.0, 1.0)
PRIOR_LOGSIG = tfd.Normal(np.log(0.1).astype("float32"), 1.0)
X_TR, Y_TR = tf.constant(x_tr), tf.constant(y_tr[:, 0])

def log_prior(ws, log_sig):
    return sum(tf.reduce_sum(PRIOR_W.log_prob(w), axis=list(range(1, w.shape.rank))) for w in ws) + PRIOR_LOGSIG.log_prob(log_sig)

def log_lik(ws, log_sig, x=X_TR, y=Y_TR):
    mu = forward(ws, x)                                           # (S, N)
    return tf.reduce_sum(tfd.Normal(mu, tf.exp(log_sig)[:, None]).log_prob(y[None, :]), axis=1)

def log_posterior(*state):                                        # state = 6 weight tensors + log_sig
    return log_prior(state[:-1], state[-1]) + log_lik(state[:-1], state[-1])

# %% [markdown]
# ## 4. MAP: the ordinary network (a single point)
# Maximise the log posterior = minimise *squared error + weight decay*. This is what standard deep learning does.

# %%
map_vars = [tf.Variable(0.5 * tf.random.normal((1,) + s)) for s in SHAPES] + [tf.Variable([np.log(0.3)], dtype=tf.float32)]
opt = tf.keras.optimizers.Adam(0.01)

@tf.function
def map_step():
    with tf.GradientTape() as tape:
        loss = -log_posterior(*map_vars)[0]
    opt.apply_gradients(zip(tape.gradient(loss, map_vars), map_vars))
    return loss

t0 = time.time()
for _ in range(4000):
    map_loss = map_step()
print(f"MAP done in {time.time()-t0:.1f}s; sigma_MAP = {float(tf.exp(map_vars[-1][0])):.3f} (truth 0.15)")
mu_map = forward(map_vars[:-1], x_grid).numpy()[0]
sig_map = float(tf.exp(map_vars[-1][0]))

# %% [markdown]
# ## 5. Variational inference: Bayes by Backprop
# Approximate the posterior by a **mean-field Gaussian** $q_{\boldsymbol\lambda}(\mathbf w)=\prod_j N(w_j\mid m_j,s_j^2)$,
# $s_j=\text{softplus}(\rho_j)$, and maximise the **evidence lower bound**
# $$\text{ELBO}(\boldsymbol\lambda)=\mathbb E_{q}\big[\log p(\mathcal D\mid\mathbf w)\big]-\text{KL}\big(q_{\boldsymbol\lambda}(\mathbf w)\,\|\,p(\mathbf w)\big)\;\le\;\log p(\mathcal D).$$
# The expectation is estimated with a few samples $\mathbf w=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim N(0,I)$
# (the **reparameterisation trick**: gradients flow through $\mathbf m$ and $\mathbf s$); the KL between Gaussians is exact.
# Parameters: $2\times 482 = 964$ numbers, twice a normal network.

# %%
inv_softplus = lambda v: np.log(np.expm1(v)).astype("float32")
q_mean = [tf.Variable(tf.identity(v)[0]) for v in map_vars]          # start at the MAP: a common warm start
q_rho = [tf.Variable(tf.fill(v.shape[1:], inv_softplus(0.01))) for v in map_vars]
q_vars = q_mean + q_rho
opt_vi = tf.keras.optimizers.Adam(0.005)
N_MC = 8

def q_dists():
    return [tfd.Normal(m, tf.nn.softplus(r)) for m, r in zip(q_mean, q_rho)]

def kl_term():
    priors = [PRIOR_W] * 6 + [PRIOR_LOGSIG]
    return sum(tf.reduce_sum(tfd.kl_divergence(q, p)) for q, p in zip(q_dists(), priors))

@tf.function
def vi_step():
    with tf.GradientTape() as tape:
        state = [d.sample(N_MC) for d in q_dists()]                  # reparameterised samples
        exp_loglik = tf.reduce_mean(log_lik(state[:-1], state[-1]))
        elbo = exp_loglik - kl_term()
        loss = -elbo
    opt_vi.apply_gradients(zip(tape.gradient(loss, q_vars), q_vars))
    return elbo, exp_loglik

t0 = time.time(); elbo_trace = []
for step in range(6000):
    elbo, ll = vi_step()
    elbo_trace.append(float(elbo))
print(f"VI done in {time.time()-t0:.1f}s; final ELBO {np.mean(elbo_trace[-200:]):.1f}")
plt.figure(figsize=(6, 3)); plt.plot(elbo_trace); plt.ylim(np.percentile(elbo_trace, 5), max(elbo_trace) + 20)
plt.xlabel("step"); plt.ylabel("ELBO"); plt.title("ELBO rises (noisily: it is a Monte Carlo estimate)"); plt.show()

# %%
S_PRED = 400
state_vi = [d.sample(S_PRED) for d in q_dists()]
f_vi = forward(state_vi[:-1], x_grid).numpy()                         # (S, grid)
sig_vi = np.exp(state_vi[-1].numpy())
print(f"VI posterior for sigma: mean {sig_vi.mean():.3f}, sd {sig_vi.std():.3f}")

# %% [markdown]
# ## 6. Hamiltonian Monte Carlo: samples from the posterior itself
# HMC treats $-\log p(\mathbf w\mid\mathcal D)$ as a landscape and simulates a frictionless particle sliding over it
# (leapfrog steps using the gradient), then accepts or rejects the end point (Metropolis). It explores
# high-dimensional posteriors far better than a random walk. We run **4 chains** in parallel, adapt the step size during
# burn-in, and start the chains from VI draws.

# %%
N_CHAINS, N_BURN, N_KEEP, N_LEAP = 4, 1000, 1000, 25

hmc = tfp.mcmc.DualAveragingStepSizeAdaptation(
    tfp.mcmc.HamiltonianMonteCarlo(target_log_prob_fn=log_posterior, step_size=0.005, num_leapfrog_steps=N_LEAP),
    num_adaptation_steps=int(0.8 * N_BURN), target_accept_prob=0.75)

init_state = [d.sample(N_CHAINS) for d in q_dists()]                 # one VI draw per chain

@tf.function(jit_compile=True)
def run_hmc(init):
    return tfp.mcmc.sample_chain(num_results=N_KEEP, num_burnin_steps=N_BURN, current_state=init, kernel=hmc,
                                 trace_fn=lambda _, pkr: pkr.inner_results.is_accepted, seed=[SEED, 1])

t0 = time.time()
samples, accepted = run_hmc(init_state)
print(f"HMC: {N_CHAINS} chains x {N_BURN + N_KEEP} iterations x {N_LEAP} leapfrog steps in {time.time()-t0:.1f}s; "
      f"acceptance rate {float(tf.reduce_mean(tf.cast(accepted, tf.float32))):.2f}")

# %% [markdown]
# **Did the chains converge?** Look at trace plots and the split-$\hat R$ (should be $<1.01$–$1.05$). For BNNs, individual
# weights are a bad thing to check: the posterior is symmetric under swapping hidden units, so different chains can sit in
# different (equivalent) modes. Check quantities that *mean* something: $\sigma$ and predictions $f(x)$.
#
# Expect $\hat R\approx1$ for $\sigma$ and for $f$ **on** the data, and large values **in the gap and outside**: there the
# chains visit genuinely different functions (the predictive is multimodal) and 1,000 draws per chain are not enough to
# mix between them. That is an honest warning, not a bug: report it, and run more or longer chains if it matters.

# %%
sig_hmc = np.exp(samples[-1].numpy())                                 # (draws, chains)
x_check = tf.constant([[-3.0], [0.25], [3.0], [5.5]])
ws_flat = [tf.reshape(w, (-1,) + tuple(w.shape[2:])) for w in samples[:-1]]   # merge draws and chains
f_check = tf.reshape(tf.transpose(forward(ws_flat, x_check)), (4, N_KEEP, N_CHAINS)).numpy()
rhat = tfp.mcmc.potential_scale_reduction(np.moveaxis(f_check, 0, -1), split_chains=True).numpy()
print("split R-hat: sigma %.3f | f(-3) %.3f  f(0.25, gap) %.3f  f(3) %.3f  f(5.5, outside) %.3f" %
      (tfp.mcmc.potential_scale_reduction(sig_hmc, split_chains=True).numpy(), *rhat))
print("split R-hat of the first weight (label switching!):",
      np.round(tfp.mcmc.potential_scale_reduction(samples[0].numpy()[:, :, 0, 0], split_chains=True).numpy(), 2))

fig, ax = plt.subplots(1, 3, figsize=(14, 3))
ax[0].plot(sig_hmc, lw=0.6); ax[0].set_title(r"trace of $\sigma$ (4 chains)")
ax[1].plot(f_check[0], lw=0.6); ax[1].set_title(r"trace of $f(-3)$: on the data")
ax[2].plot(f_check[3], lw=0.6); ax[2].set_title(r"trace of $f(5.5)$: far from the data")
plt.show()

# %%
thin = slice(None, None, 10)
ws_hmc = [tf.reshape(w[thin], (-1,) + tuple(w.shape[2:])) for w in samples[:-1]]
f_hmc = forward(ws_hmc, x_grid).numpy()
sig_hmc_s = sig_hmc[thin].reshape(-1)
print("HMC draws used for prediction:", f_hmc.shape[0], f"| sigma: mean {sig_hmc_s.mean():.3f}, sd {sig_hmc_s.std():.3f}")

# %% [markdown]
# ## 7. Compare: MAP vs VI vs HMC
# Predictive mean $\pm 2$ sd of $p(y^\*\mid x^\*,\mathcal D)$: total variance $=\text{Var}_{\mathbf w}[f_{\mathbf w}(x)]+\mathbb E[\sigma^2]$.

# %%
def summarise(f, sig):
    mu = f.mean(0)
    sd = np.sqrt(f.var(0) + np.mean(sig**2))
    return mu, sd

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
panels = [("MAP (an ordinary network)", mu_map, np.full_like(mu_map, sig_map), None),
          ("VI: mean-field Gaussian", *summarise(f_vi, sig_vi), f_vi[:20]),
          ("HMC: 4 chains", *summarise(f_hmc, sig_hmc_s), f_hmc[::20])]
for a, (name, mu, sd, draws) in zip(ax, panels):
    a.fill_between(x_grid[:, 0], mu - 2 * sd, mu + 2 * sd, alpha=0.25, color="tab:blue")
    if draws is not None:
        a.plot(x_grid, draws.T, color="tab:blue", lw=0.5, alpha=0.4)
    a.plot(x_grid, mu, color="tab:blue"); a.scatter(x_tr, y_tr, s=5, color="k"); a.plot(x_grid, truth(x_grid), "k--", lw=1)
    a.set_title(name); a.set_ylim(-4, 4)
plt.show()

# %% [markdown]
# Typically: MAP has a constant band (noise only); **VI** widens in the gap and outside but is often too narrow
# (mean-field VI is known to *under*-estimate posterior variance); **HMC** is the gold standard for this small network
# and shows the widest, most honest bands away from the data. HMC does not scale to millions of weights; VI, ensembles,
# MC dropout and Laplace approximations do.

# %% [markdown]
# ## 8. Aleatoric vs epistemic uncertainty
# New data whose **noise grows** with $x$. A *heteroscedastic* BNN outputs a mean $\mu_{\mathbf w}(x)$ and a noise sd
# $\sigma_{\mathbf w}(x)$. By the law of total variance,
# $$\operatorname{Var}(y^\*\mid x^\*,\mathcal D)=\underbrace{\mathbb E_{\mathbf w}\big[\sigma^2_{\mathbf w}(x^\*)\big]}_{\text{aleatoric: noise in the data}}
# +\underbrace{\operatorname{Var}_{\mathbf w}\big[\mu_{\mathbf w}(x^\*)\big]}_{\text{epistemic: doubt about }\mathbf w}.$$
# More data shrink the epistemic part, never the aleatoric part. We fit it with VI (same code, 2 outputs).

# %%
r2 = np.random.default_rng(7)
xh = np.concatenate([r2.uniform(-4, -1, 150), r2.uniform(1.5, 4, 150)]).astype("float32")[:, None]
noise_sd = lambda x: 0.05 + 0.12 * (x + 4)                            # 0.05 at x=-4, about 1 at x=4
yh = (truth(xh) + r2.normal(0, 1, xh.shape) * noise_sd(xh)).astype("float32")
XH, YH = tf.constant(xh), tf.constant(yh[:, 0])

SHAPES2 = [(1, H), (H,), (H, H), (H,), (H, 2), (2,)]
def forward2(ws, x):
    W1, b1, W2, b2, W3, b3 = ws
    h = ACT(tf.einsum("nd,sdh->snh", x, W1) + b1[:, None, :])
    h = ACT(tf.einsum("snh,shk->snk", h, W2) + b2[:, None, :])
    out = tf.einsum("snh,sho->sno", h, W3) + b3[:, None, :]
    return out[..., 0], 1e-3 + tf.nn.softplus(out[..., 1] - 1.0)     # mean, noise sd

h_mean = [tf.Variable(0.3 * tf.random.normal(s)) for s in SHAPES2]
h_rho = [tf.Variable(tf.fill(s, inv_softplus(0.01))) for s in SHAPES2]
h_vars = h_mean + h_rho
opt_h = tf.keras.optimizers.Adam(0.005)

@tf.function
def vi_step_het():
    with tf.GradientTape() as tape:
        qs = [tfd.Normal(m, tf.nn.softplus(r)) for m, r in zip(h_mean, h_rho)]
        ws = [q.sample(N_MC) for q in qs]
        mu, sd = forward2(ws, XH)
        ell = tf.reduce_mean(tf.reduce_sum(tfd.Normal(mu, sd).log_prob(YH[None, :]), axis=1))
        kl = sum(tf.reduce_sum(tfd.kl_divergence(q, PRIOR_W)) for q in qs)
        loss = -(ell - kl)
    opt_h.apply_gradients(zip(tape.gradient(loss, h_vars), h_vars))
    return -loss

t0 = time.time()
for _ in range(8000):
    vi_step_het()
print(f"heteroscedastic VI fitted in {time.time()-t0:.1f}s")

ws = [tfd.Normal(m, tf.nn.softplus(r)).sample(S_PRED) for m, r in zip(h_mean, h_rho)]
mu_s, sd_s = [t.numpy() for t in forward2(ws, x_grid)]
alea = np.sqrt((sd_s**2).mean(0)); epi = mu_s.std(0); mu_h = mu_s.mean(0); tot = np.sqrt(alea**2 + epi**2)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].fill_between(x_grid[:, 0], mu_h - 2 * tot, mu_h + 2 * tot, alpha=0.2, color="tab:red", label="±2 total sd")
ax[0].fill_between(x_grid[:, 0], mu_h - 2 * epi, mu_h + 2 * epi, alpha=0.5, color="tab:blue", label="±2 epistemic sd")
ax[0].scatter(xh, yh, s=4, color="k"); ax[0].plot(x_grid, mu_h, color="tab:blue"); ax[0].set_ylim(-5, 5); ax[0].legend(fontsize=8)
ax[0].set_title("Heteroscedastic BNN")
ax[1].plot(x_grid, alea, color="tab:red", label="aleatoric sd  (data noise)")
ax[1].plot(x_grid, epi, color="tab:blue", label="epistemic sd  (weight uncertainty)")
ax[1].plot(x_grid, noise_sd(x_grid), "k:", lw=1, label="true noise sd")
ax[1].axvspan(-4, -1, color="grey", alpha=0.08); ax[1].axvspan(1.5, 4, color="grey", alpha=0.08)
ax[1].set_ylim(0, 2.5); ax[1].legend(fontsize=8); ax[1].set_title("The two kinds of uncertainty (grey: where the data are)")
plt.show()

# %% [markdown]
# ## 9. Calibration: do the intervals mean what they say?
# For each nominal level $p$ (10%, …, 90%, 95%), compute the share of **test** points inside the central $p$-interval
# of the predictive distribution. A calibrated model lies on the diagonal. We look separately at test points **inside** the
# data range and **outside** (the gap and beyond $\pm4$). We also report the test **negative log predictive density**
# (lower is better; a proper scoring rule that rewards both accuracy and honest uncertainty).

# %%
from scipy.stats import norm

def predictive_draws(model, x, S=400):
    if model == "MAP":
        mu = forward(map_vars[:-1], x).numpy()
        return np.repeat(mu, S, 0), np.full((S, 1), sig_map)
    if model == "VI":
        st = [d.sample(S) for d in q_dists()]
        return forward(st[:-1], x).numpy(), np.exp(st[-1].numpy())[:, None]
    idx = rng.choice(N_KEEP * N_CHAINS, S, replace=False)
    ws_all = [tf.gather(tf.reshape(w, (-1,) + tuple(w.shape[2:])), idx) for w in samples[:-1]]
    return forward(ws_all, x).numpy(), sig_hmc.reshape(-1)[idx][:, None]

levels = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for model, c in [("MAP", "tab:gray"), ("VI", "tab:orange"), ("HMC", "tab:blue")]:
    f, s = predictive_draws(model, tf.constant(x_te))
    # predictive = mixture of N(f_s, s_s^2): sample it, then take empirical quantiles
    y_sim = f + s * rng.normal(size=f.shape)
    nlpd = -np.mean(np.log(np.mean(norm.pdf(y_te[:, 0][None, :], f, s), axis=0) + 1e-300))
    for a, mask, where in [(ax[0], in_range, "inside data range"), (ax[1], ~in_range, "gap + outside")]:
        cov = [np.mean((y_te[mask, 0] >= np.quantile(y_sim[:, mask], (1 - p) / 2, axis=0)) &
                       (y_te[mask, 0] <= np.quantile(y_sim[:, mask], (1 + p) / 2, axis=0))) for p in levels]
        a.plot(levels, cov, "o-", color=c, ms=4, label=model)
        a.set_title(f"Coverage, test points {where}")
    print(f"{model:4s} test NLPD (all test points): {nlpd:8.3f}")
for a in ax:
    a.plot([0, 1], [0, 1], "k--", lw=1); a.set(xlabel="nominal level", ylabel="observed coverage", xlim=(0, 1), ylim=(0, 1))
    a.legend(); a.set_aspect("equal")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Read the plots.** Inside the data range all three methods are roughly calibrated: the noise dominates and every method
# estimates $\sigma$ well (VI slightly over-estimates it, so its intervals are a bit too wide). Away from the data the MAP
# network is badly **over-confident**: its 95% intervals contain only about a third of the points. VI helps, and HMC is the most
# honest, but neither reaches the diagonal: far from the data, *the prior and the architecture* decide what the model believes,
# and our prior does not "know" that the true curve keeps rising. Bayesian deep learning does not make extrapolation safe; it
# makes the model **say when it is extrapolating**, which is what a decision-maker needs.
#
# ## ✍️ Exercises (pick one)
# **E1.** Change the prior scale `PRIOR_W = tfd.Normal(0., 1.)` to `0.3` and to `3.0`, and re-run sections 3–7.
# How do the bands in the gap change? (Prior choice matters most exactly where there are no data.)
#
# **E2.** Give the training data a third cluster in the gap (append 30 points with $x\in(-0.5, 0.5)$) and re-fit VI.
# Which kind of uncertainty shrinks there?
#
# **E3.** Increase `N_KEEP` to 3000 and compare the R-hat values. Why does the R-hat of a single *weight* stay bad?
#
# <details><summary><b>Hints</b></summary>
#
# **E1.** Small prior scale → stiffer, over-smoothed fits and narrow bands; large scale → wiggly functions and much wider
# bands in the gap and outside. **E2.** The epistemic part collapses where the new points are; the aleatoric part does not change.
# **E3.** Hidden units can be permuted (and, for ReLU, rescaled between layers) without changing $f$: the posterior has many
# identical modes, and different chains settle in different ones. Predictions are invariant to this, weights are not.
# </details>
