# %% [markdown]
# # Lab 3 · Case studies: forecasting CO$_2$ (climate) and Value-at-Risk (finance)
# **Short course: Bayesian Neural Networks and Probabilistic Deep Learning** — Rishikesh Yadav (IIT Mandi)
#
# ≈ 10 minutes in class, the rest as homework. Two small but real workflows where **uncertainty is the product**:
#
# * **Climate:** atmospheric CO$_2$ at Mauna Loa (Keeling curve, 1958–2001, shipped with `statsmodels`). Train up to 1990,
#   forecast 1991–2001. How fast should the forecast band widen?
# * **Finance:** daily returns with volatility clustering. A risk manager needs the 1% quantile of tomorrow's return
#   (the 99% **Value-at-Risk**); a bad uncertainty model means too many (or too few) violations.
#   *The returns here are simulated from a GARCH(1,1) model so the notebook runs offline and we know the truth.*
#
# Tool: a **deep ensemble of probabilistic networks** in Keras. Each member outputs a mean and a standard deviation and is
# trained by Gaussian negative log-likelihood; the ensemble mixes them. It is the most widely used "practical Bayesian"
# deep-learning method, because it scales to any network you can train once.

# %%
import subprocess, sys, importlib.util
for mod, pipname in [("tensorflow_probability", "tensorflow-probability[tf]"), ("statsmodels", "statsmodels")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pipname])

# %%
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
import tensorflow_probability as tfp
import statsmodels.api as sm
from scipy import stats
tfd = tfp.distributions

SEED = 2026
rng = np.random.default_rng(SEED); keras.utils.set_random_seed(SEED)
plt.rcParams.update({"figure.figsize": (10, 3.6), "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## A probabilistic network and a deep ensemble (shared by both case studies)
# Output layer: 2 numbers $\to$ mean $\mu(\mathbf x)$ and sd $\sigma(\mathbf x)=\text{softplus}(\cdot)$. Loss: $-\log N(y\mid\mu(\mathbf x),\sigma^2(\mathbf x))$.
# The ensemble predictive is the equal-weight **mixture** of the $M$ members' Gaussians; its variance splits into
# aleatoric (mean of the $\sigma_m^2$) and epistemic (variance of the $\mu_m$) parts.

# %%
def gaussian_nll(y, out):
    return -tf.reduce_mean(tfd.Normal(out[:, :1], 1e-4 + tf.nn.softplus(out[:, 1:])).log_prob(y))

def prob_net(n_in, width=64, depth=2, l2=1e-4):
    layers = [keras.Input(shape=(n_in,))]
    layers += [keras.layers.Dense(width, activation="relu", kernel_regularizer=keras.regularizers.l2(l2)) for _ in range(depth)]
    layers += [keras.layers.Dense(2)]
    return keras.Sequential(layers)

def fit_ensemble(X, y, M=5, epochs=300, lr=3e-3, batch=64, **kw):
    members = []
    for m in range(M):
        keras.utils.set_random_seed(SEED + m)
        net = prob_net(X.shape[1], **kw)
        net.compile(optimizer=keras.optimizers.Adam(lr), loss=gaussian_nll)
        net.fit(X, y, epochs=epochs, batch_size=batch, verbose=0)
        members.append(net)
    return members

def predict_ensemble(members, X):
    outs = np.stack([m.predict(X, verbose=0, batch_size=4096) for m in members])      # (M, N, 2)
    mu, sd = outs[..., 0], 1e-4 + np.log1p(np.exp(outs[..., 1]))
    mean = mu.mean(0)
    alea, epi = np.sqrt((sd**2).mean(0)), mu.std(0)
    return mean, np.sqrt(alea**2 + epi**2), alea, epi, mu, sd

def mixture_quantile(mu, sd, q, lo=-1e4, hi=1e4, iters=60):
    """Quantile of an equal-weight Gaussian mixture, by bisection, for every column."""
    lo = np.full(mu.shape[1], lo); hi = np.full(mu.shape[1], hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        cdf = stats.norm.cdf((mid[None, :] - mu) / sd).mean(0)
        lo, hi = np.where(cdf < q, mid, lo), np.where(cdf < q, hi, mid)
    return (lo + hi) / 2

# %% [markdown]
# ## Case study 1 (climate): the Keeling curve
# Weekly CO$_2$ (ppm) → monthly means. Inputs: time $t$ (decades since 1958) and $\sin 2\pi t_y,\cos 2\pi t_y$ for the
# seasonal cycle ($t_y$ in years). Train on 1958–1990, test on 1991–2001. The target is standardised for training.

# %%
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
t_years = (co2.index.year + (co2.index.month - 0.5) / 12).to_numpy()
X_all = np.column_stack([(t_years - 1958) / 10, np.sin(2 * np.pi * t_years), np.cos(2 * np.pi * t_years)]).astype("float32")
y_all = co2.to_numpy().astype("float32")
train = t_years < 1991
y_mu, y_sd = y_all[train].mean(), y_all[train].std()
z_all = ((y_all - y_mu) / y_sd)[:, None]
print(f"{train.sum()} training months (1958-1990), {(~train).sum()} test months (1991-2001)")

ens_co2 = fit_ensemble(X_all[train], z_all[train], M=5, epochs=400, lr=3e-3, batch=32)
mean, tot, alea, epi, mu_m, sd_m = predict_ensemble(ens_co2, X_all)
mean, tot, alea, epi, mu_m = mean * y_sd + y_mu, tot * y_sd, alea * y_sd, epi * y_sd, mu_m * y_sd + y_mu

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
ax[0].plot(t_years, y_all, color="k", lw=0.8, label="observed")
ax[0].plot(t_years[~train], mu_m[:, ~train].T, color="tab:blue", lw=0.6, alpha=0.6)
ax[0].fill_between(t_years, mean - 2 * tot, mean + 2 * tot, color="tab:blue", alpha=0.25, label="ensemble ±2 sd")
ax[0].axvline(1991, color="tab:red", ls="--"); ax[0].text(1991.3, y_all.min() + 2, "forecast →", color="tab:red")
ax[0].set(xlabel="year", ylabel="CO$_2$ (ppm)", title="Keeling curve: 5-member probabilistic deep ensemble"); ax[0].legend(loc="upper left")
ax[1].plot(t_years, alea, color="tab:red", label="aleatoric sd"); ax[1].plot(t_years, epi, color="tab:blue", label="epistemic sd")
ax[1].axvline(1991, color="tab:red", ls="--"); ax[1].set(xlabel="year", ylabel="ppm", title="Where the uncertainty comes from"); ax[1].legend()
plt.tight_layout(); plt.show()

test = ~train
rmse = np.sqrt(np.mean((mean[test] - y_all[test])**2))
cover = np.mean(np.abs(y_all[test] - mean[test]) < 1.96 * tot[test])
print(f"test RMSE {rmse:.2f} ppm | 95% band covers {cover:.0%} of test months | epistemic sd: 1990 {epi[train][-1]:.2f}, 2001 {epi[-1]:.2f} ppm")

# %% [markdown]
# **Discussion.** In the training period the band is the month-to-month noise (aleatoric). After 1991 the members
# **disagree more and more** about the trend (epistemic): the band fans out, as it should for an 11-year extrapolation.
# Whether it fans out *enough* depends on the architecture and the ensemble size: check the printed coverage. A physical
# model or a Gaussian process with a trend kernel encodes more prior knowledge and usually extrapolates better; the network
# brings flexibility. Hybrids ("physics-informed" or statistical + neural) are an active research area.

# %% [markdown]
# ## Case study 2 (finance): 99% Value-at-Risk with volatility clustering
# Simulate 4,000 daily returns from a GARCH(1,1): $r_t=\sigma_t\varepsilon_t$, $\sigma_t^2=\omega+\alpha r_{t-1}^2+\beta\sigma_{t-1}^2$,
# with Student-$t$ shocks (fat tails). The **99% VaR** is the 1% quantile of tomorrow's return; a good model is violated on
# about 1% of days, and violations should not cluster. Inputs: the last 10 absolute returns.

# %%
def simulate_garch(n, omega=0.02, alpha=0.08, beta=0.9, nu=6, seed=SEED):
    r_ = np.random.default_rng(seed)
    eps = r_.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    r, s2 = np.zeros(n), np.zeros(n); s2[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        s2[t] = omega + alpha * r[t - 1]**2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * eps[t]
    return r, np.sqrt(s2)

ret, true_sd = simulate_garch(4000)
LAGS = 10
Xf = np.column_stack([np.abs(ret[LAGS - k - 1:len(ret) - k - 1]) for k in range(LAGS)]).astype("float32")
yf = ret[LAGS:].astype("float32")[:, None]
sd_f = true_sd[LAGS:]
n_tr = 3000
print(Xf.shape, "| train", n_tr, "days, test", len(yf) - n_tr, "days")

ens_fin = fit_ensemble(Xf[:n_tr], yf[:n_tr], M=5, epochs=60, lr=1e-3, batch=128, width=32)
_, tot_f, _, _, mu_f, sdm_f = predict_ensemble(ens_fin, Xf[n_tr:])
var_nn = mixture_quantile(mu_f, sdm_f, 0.01, lo=-50, hi=50)
var_const = np.quantile(yf[:n_tr, 0], 0.01) * np.ones(len(yf) - n_tr)          # "historical simulation": one number
var_true = stats.t.ppf(0.01, 6) / np.sqrt(6 / 4) * sd_f[n_tr:]                  # the oracle

# %%
y_test = yf[n_tr:, 0]

def kupiec(viol, p=0.01):
    """Kupiec (1995) unconditional-coverage likelihood-ratio test; returns the p-value."""
    n, x = len(viol), int(viol.sum())
    ph = max(x / n, 1e-12)
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - ph) - (x * np.log(ph) if x > 0 else 0))
    return 1 - stats.chi2.cdf(lr, 1)

fig, ax = plt.subplots(figsize=(14, 3.8))
days = np.arange(len(y_test))
ax.plot(days, y_test, color="grey", lw=0.6, label="return")
for v, name, c in [(var_const, "constant (historical) VaR", "tab:orange"), (var_nn, "probabilistic-network VaR", "tab:blue"),
                   (var_true, "true VaR (oracle)", "k")]:
    viol = y_test < v
    ax.plot(days, v, color=c, lw=1.2 if c != "k" else 0.8, ls="-" if c != "k" else ":", label=f"{name}: {viol.mean():.1%} violations")
    print(f"{name:28s} violations {viol.sum():3d} / {len(viol)} = {viol.mean():.2%} | Kupiec p-value {kupiec(viol):.3f} "
          f"| violations in calm/turbulent half: {viol[sd_f[n_tr:] < np.median(sd_f[n_tr:])].sum()}/{viol[sd_f[n_tr:] >= np.median(sd_f[n_tr:])].sum()}")
ax.set(xlabel="test day", ylabel="daily return (%)", title="99% Value-at-Risk: a constant line vs a forecast that tracks volatility")
ax.legend(fontsize=8, loc="lower left"); plt.show()

# %% [markdown]
# **Discussion.** The constant VaR may get roughly 1% violations *on average*, but they **bunch together** in turbulent
# periods (see the calm/turbulent split): exactly when losses hurt. The probabilistic network tracks volatility, so its
# violations are spread more evenly. Its quantile comes from a Gaussian mixture while the shocks are Student-$t$: a likelihood
# with fatter tails (e.g. `tfd.StudentT`) is a one-line change worth trying.
#
# ## ✍️ Homework ideas
# 1. **Climate.** Replace the deep ensemble by MC dropout (notebook 01) or the VI BNN (notebook 02) and compare the 2001 band.
#    Then try $M=10$ members: does coverage improve?
# 2. **Finance.** Change the loss to a Student-$t$ negative log-likelihood (a third output for the degrees of freedom,
#    `tfd.StudentT(df, loc, scale)`), recompute the 99% VaR and the Kupiec p-value.
# 3. **Environment.** Try the same workflow on a data set from your own field: daily rainfall or river flow (heavy tails:
#    use a Gamma or log-normal likelihood), or air-quality PM$_{2.5}$. Report a forecast *with* a calibrated interval.
#
# ### Further reading
# * Lakshminarayanan, Pritzel & Blundell (2017). *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS. <https://arxiv.org/abs/1612.01474>
# * Kendall & Gal (2017). *What uncertainties do we need in Bayesian deep learning for computer vision?* <https://arxiv.org/abs/1703.04977>
# * TensorFlow Probability tutorials: <https://www.tensorflow.org/probability/examples>
