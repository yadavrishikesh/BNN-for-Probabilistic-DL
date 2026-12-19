"""Figures for the slides of "Bayesian Neural Networks and Probabilistic Deep Learning".
Runs the lab scripts (notebooks/src/02_*.py and 03_*.py) to reuse their results, then draws the slide figures.
Run from this folder:  python make_figures.py      (needs numpy, scipy, matplotlib, tensorflow, tensorflow-probability,
statsmodels; about 3 minutes on a laptop CPU)
"""
import os
import runpy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats

plt.show = lambda *a, **k: plt.close("all")            # silence the labs' own plots
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GREEN, ORANGE, GREY = "#276DC3", "#B03A2E", "#2F6F5E", "#E08214", "#7C8296"
rng = np.random.default_rng(2026)
SRC = os.path.join("..", "..", "notebooks", "src")

# ---------------------------------------------------------------- 1. Bayes: chai example
th = np.linspace(0.001, 0.999, 400)
a, b, n, k = 2, 2, 10, 7
lik = stats.binom.pmf(k, n, th); lik /= lik.sum() * (th[1] - th[0])
fig, ax = plt.subplots(figsize=(4.6, 2.7))
ax.plot(th, stats.beta.pdf(th, a, b), color=GREY, lw=2, label="prior Beta(2, 2)")
ax.plot(th, lik, color=ORANGE, lw=2, ls="--", label="likelihood: 7 of 10 hot")
ax.plot(th, stats.beta.pdf(th, a + k, b + n - k), color=BLUE, lw=2.5, label="posterior Beta(9, 5)")
ax.fill_between(th, stats.beta.pdf(th, a + k, b + n - k), where=(th > stats.beta.ppf(0.025, 9, 5)) & (th < stats.beta.ppf(0.975, 9, 5)),
                color=BLUE, alpha=0.15)
ax.set(xlabel=r"$\theta$ = P(a cup of canteen chai is hot)", yticks=[]); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
plt.tight_layout(); fig.savefig("bayes_chai.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 2. Bayesian linear regression
phi = lambda x: np.stack([np.ones_like(x), x, x**2, x**3], 1)
x = np.concatenate([rng.uniform(-3, -1, 8), rng.uniform(1.5, 2.5, 6)]); f = lambda x: 0.5 * x + 0.3 * np.sin(2 * x)
sig, alpha = 0.3, 1.0; y = f(x) + rng.normal(0, sig, x.size)
P = phi(x); S = np.linalg.inv(alpha * np.eye(4) + P.T @ P / sig**2); m = S @ P.T @ y / sig**2
xg = np.linspace(-4, 4, 300); G = phi(xg); W = rng.multivariate_normal(m, S, 25)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.7), sharey=True)
ax[0].plot(xg, G @ W.T, color=BLUE, lw=0.8, alpha=0.4); ax[0].scatter(x, y, color="k", s=12, zorder=3)
ax[0].set_title("25 draws from the posterior: 25 curves", fontsize=9)
sd = np.sqrt(np.einsum("ij,jk,ik->i", G, S, G) + sig**2)
ax[1].fill_between(xg, G @ m - 2 * sd, G @ m + 2 * sd, color=BLUE, alpha=0.2); ax[1].plot(xg, G @ m, color=BLUE)
ax[1].plot(xg, f(xg), "k--", lw=1); ax[1].scatter(x, y, color="k", s=12, zorder=3)
ax[1].set_title("predictive mean ± 2 sd", fontsize=9)
for a_ in ax: a_.set_ylim(-4, 4)
plt.tight_layout(); fig.savefig("bayes_linreg.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 3. mean-field VI vs true posterior (2-D Gaussian)
Sig = np.array([[1.0, 0.9], [0.9, 1.0]]); Lam = np.linalg.inv(Sig)
def ell(ax, cov, color, label, ls="-"):
    vals, vecs = np.linalg.eigh(cov)
    for r in [1, 2]:
        e = Ellipse((0, 0), 2 * r * np.sqrt(vals[1]), 2 * r * np.sqrt(vals[0]), angle=np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])),
                    fill=False, ec=color, lw=2, ls=ls, label=label if r == 1 else None)
        ax.add_patch(e)
fig, ax = plt.subplots(figsize=(3.0, 3.0))
ell(ax, Sig, "k", "true posterior")
ell(ax, np.diag(1 / np.diag(Lam)), RED, r"VI: $\min\,$KL$(q\|p)$")
ell(ax, np.diag(np.diag(Sig)), BLUE, r"$\min\,$KL$(p\|q)$", ls="--")
ax.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), xlabel="$w_1$", ylabel="$w_2$", aspect="equal")
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=1)
plt.tight_layout(); fig.savefig("vi_meanfield.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 4. random-walk Metropolis vs HMC on a correlated Gaussian
Sig2 = np.array([[1.0, 0.95], [0.95, 1.0]]); L2 = np.linalg.inv(Sig2)
logp = lambda q: -0.5 * q @ L2 @ q; grad = lambda q: -L2 @ q
def rwm(n, step=0.3):
    q = np.array([-2.0, -1.6]); out = [q]
    for _ in range(n):
        p = q + step * rng.normal(size=2)
        if np.log(rng.uniform()) < logp(p) - logp(q): q = p
        out.append(q)
    return np.array(out)
def hmc(n, eps=0.12, L=20):
    q = np.array([-2.0, -1.6]); out = [q]; paths = []
    for _ in range(n):
        p0 = rng.normal(size=2); qq, pp = q.copy(), p0.copy(); path = [qq.copy()]
        pp = pp + 0.5 * eps * grad(qq)
        for l in range(L):
            qq = qq + eps * pp; path.append(qq.copy())
            if l < L - 1: pp = pp + eps * grad(qq)
        pp = pp + 0.5 * eps * grad(qq)
        if np.log(rng.uniform()) < (logp(qq) - 0.5 * pp @ pp) - (logp(q) - 0.5 * p0 @ p0): q = qq
        out.append(q); paths.append(np.array(path))
    return np.array(out), paths
g1, g2 = np.meshgrid(np.linspace(-3, 3, 150), np.linspace(-3, 3, 150))
Z = np.exp(-0.5 * (L2[0, 0] * g1**2 + 2 * L2[0, 1] * g1 * g2 + L2[1, 1] * g2**2))
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
for a_ in ax: a_.contour(g1, g2, Z, levels=5, colors=GREY, linewidths=0.7); a_.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3))
r = rwm(60); ax[0].plot(r[:, 0], r[:, 1], "o-", color=RED, ms=2.5, lw=0.8); ax[0].set_title("random-walk Metropolis: 60 steps", fontsize=9)
h, paths = hmc(12)
for pth in paths: ax[1].plot(pth[:, 0], pth[:, 1], color=BLUE, lw=0.6, alpha=0.5)
ax[1].plot(h[:, 0], h[:, 1], "o", color=BLUE, ms=4); ax[1].set_title("HMC: 12 iterations (lines: leapfrog paths)", fontsize=9)
plt.tight_layout(); fig.savefig("mcmc_rwm_hmc.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 5. reliability diagram (illustrative classifier)
n = 20000
p_true = rng.beta(2, 2, n); yb = rng.uniform(size=n) < p_true
logit = np.log(p_true / (1 - p_true))
p_over = 1 / (1 + np.exp(-2.5 * logit))                 # an over-confident model: logits too large
p_temp = 1 / (1 + np.exp(-logit))                       # after temperature scaling (T = 2.5)
bins = np.linspace(0, 1, 11)
def rel(p):
    idx = np.digitize(p, bins) - 1; idx = np.clip(idx, 0, 9)
    conf = np.array([p[idx == i].mean() for i in range(10)]); acc = np.array([yb[idx == i].mean() for i in range(10)])
    w = np.array([(idx == i).mean() for i in range(10)]); return conf, acc, np.sum(w * np.abs(acc - conf))
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
for a_, p, title in [(ax[0], p_over, "over-confident network"), (ax[1], p_temp, "after temperature scaling")]:
    conf, acc, ece = rel(p)
    a_.bar(bins[:-1] + 0.05, acc, width=0.09, color=BLUE, alpha=0.8, label="observed frequency")
    a_.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    a_.set(title=f"{title}\nECE = {ece:.3f}", xlabel="predicted probability", xlim=(0, 1), ylim=(0, 1))
    a_.title.set_fontsize(9)
ax[0].set_ylabel("fraction positive"); ax[0].legend(fontsize=7, frameon=False, loc="upper left")
plt.tight_layout(); fig.savefig("reliability.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 6. results of lab 2 (VI, HMC, calibration, aleatoric/epistemic)
L = runpy.run_path(os.path.join(SRC, "02_BNN_VI_and_HMC_with_TFP.py"))
xg2, xt, yt, truth = L["x_grid"][:, 0], L["x_tr"][:, 0], L["y_tr"][:, 0], L["truth"]

def band(ax, mu, sd, title, draws=None, c=BLUE):
    ax.fill_between(xg2, mu - 2 * sd, mu + 2 * sd, color=c, alpha=0.22)
    if draws is not None: ax.plot(xg2, draws.T, color=c, lw=0.4, alpha=0.35)
    ax.plot(xg2, mu, color=c, lw=1.5); ax.scatter(xt, yt, s=4, color="k", zorder=3); ax.plot(xg2, truth(xg2), "k--", lw=0.8)
    ax.set_ylim(-4, 4); ax.set_title(title, fontsize=9)

# teaser: ordinary network vs Bayesian network
fig, ax = plt.subplots(1, 2, figsize=(8, 2.7), sharey=True)
band(ax[0], L["mu_map"], np.full_like(L["mu_map"], L["sig_map"]), "an ordinary network: equally sure everywhere", c=GREY)
mu, sd = L["summarise"](L["f_hmc"], L["sig_hmc_s"])
band(ax[1], mu, sd, "a Bayesian network: knows where it has no data", draws=L["f_hmc"][::25])
for a_ in ax: a_.axvspan(-1, 1.5, color=ORANGE, alpha=0.08); a_.axvspan(4, 6, color=ORANGE, alpha=0.08); a_.axvspan(-6, -4, color=ORANGE, alpha=0.08)
plt.tight_layout(); fig.savefig("teaser.pdf"); plt.close(fig)

# MAP / VI / HMC
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.7), sharey=True)
band(ax[0], L["mu_map"], np.full_like(L["mu_map"], L["sig_map"]), "MAP (point estimate)", c=GREY)
band(ax[1], *L["summarise"](L["f_vi"], L["sig_vi"]), "VI: mean-field Gaussian", draws=L["f_vi"][:20], c=ORANGE)
band(ax[2], *L["summarise"](L["f_hmc"], L["sig_hmc_s"]), "HMC: 4 chains x 1000 draws", draws=L["f_hmc"][::20])
plt.tight_layout(); fig.savefig("map_vi_hmc.pdf"); plt.close(fig)

# prior predictive
fig, ax = plt.subplots(1, 3, figsize=(10, 2.5), sharey=True)
for a_, s in zip(ax, [0.5, 1.0, 2.0]):
    fp = L["forward"](L["sample_prior"](s, 12), L["x_grid"]).numpy()
    a_.plot(xg2, fp.T, lw=1); a_.set_title(f"prior N(0, {s}$^2$) on every weight", fontsize=9); a_.set_ylim(-6, 6)
plt.tight_layout(); fig.savefig("prior_predictive.pdf"); plt.close(fig)

# aleatoric / epistemic
fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.8))
mu_h, tot, alea, epi = L["mu_h"], L["tot"], L["alea"], L["epi"]
ax[0].fill_between(xg2, mu_h - 2 * tot, mu_h + 2 * tot, color=RED, alpha=0.18, label="±2 total sd")
ax[0].fill_between(xg2, mu_h - 2 * epi, mu_h + 2 * epi, color=BLUE, alpha=0.45, label="±2 epistemic sd")
ax[0].scatter(L["xh"][:, 0], L["yh"][:, 0], s=3, color="k"); ax[0].plot(xg2, mu_h, color=BLUE); ax[0].set_ylim(-5, 5)
ax[0].legend(fontsize=7, frameon=False, loc="lower left"); ax[0].set_title("heteroscedastic BNN (VI)", fontsize=9)
ax[1].plot(xg2, alea, color=RED, lw=2, label="aleatoric sd (noise)"); ax[1].plot(xg2, epi, color=BLUE, lw=2, label="epistemic sd (weights)")
ax[1].plot(xg2, L["noise_sd"](xg2), "k:", lw=1, label="true noise sd")
for lo, hi in [(-4, -1), (1.5, 4)]: ax[1].axvspan(lo, hi, color=GREY, alpha=0.1)
ax[1].set_ylim(0, 2.5); ax[1].legend(fontsize=7, frameon=False, loc="upper left"); ax[1].set_title("grey: where the data are", fontsize=9)
plt.tight_layout(); fig.savefig("alea_epi.pdf"); plt.close(fig)

# calibration (coverage) on test points
import tensorflow as tf
levels = L["levels"]; x_te, y_te, inr = L["x_te"], L["y_te"][:, 0], L["in_range"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for model, c in [("MAP", GREY), ("VI", ORANGE), ("HMC", BLUE)]:
    fd, sd_ = L["predictive_draws"](model, tf.constant(x_te))
    ys = fd + sd_ * rng.normal(size=fd.shape)
    for a_, mask in [(ax[0], inr), (ax[1], ~inr)]:
        cov = [np.mean((y_te[mask] >= np.quantile(ys[:, mask], (1 - p) / 2, 0)) & (y_te[mask] <= np.quantile(ys[:, mask], (1 + p) / 2, 0))) for p in levels]
        a_.plot(levels, cov, "o-", color=c, ms=3, label=model)
for a_, t in zip(ax, ["test points inside the data", "in the gap and outside"]):
    a_.plot([0, 1], [0, 1], "k--", lw=1); a_.set(xlabel="nominal level of the interval", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    a_.set_title(t, fontsize=9)
ax[0].set_ylabel("observed coverage"); ax[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); fig.savefig("coverage.pdf"); plt.close(fig)

# HMC traces
fig, ax = plt.subplots(3, 1, figsize=(4.6, 4.4), sharex=True)
ax[0].plot(L["sig_hmc"], lw=0.5); ax[0].set_ylabel(r"$\sigma$", fontsize=9)
ax[1].plot(L["f_check"][0], lw=0.5); ax[1].set_ylabel(r"$f(-3)$", fontsize=9); ax[1].set_title("on the data: chains agree", fontsize=8)
ax[2].plot(L["f_check"][3], lw=0.5); ax[2].set_ylabel(r"$f(5.5)$", fontsize=9); ax[2].set_title("far from the data: chains wander", fontsize=8)
ax[0].set_title("4 HMC chains, after burn-in", fontsize=8); ax[2].set_xlabel("iteration")
plt.tight_layout(); fig.savefig("hmc_traces.pdf"); plt.close(fig)
with open("results_lab2.txt", "w") as fh:
    fh.write(f"sigma_MAP {L['sig_map']:.3f}; VI sigma {L['sig_vi'].mean():.3f}; HMC sigma {L['sig_hmc_s'].mean():.3f}\n")

# ---------------------------------------------------------------- 7. results of lab 3 (CO2, VaR)
C = runpy.run_path(os.path.join(SRC, "03_Case_Studies_Climate_and_Finance.py"))
t, yv, mean, tot, epi, alea, tr = C["t_years"], C["y_all"], C["mean"], C["tot"], C["epi"], C["alea"], C["train"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 2.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax[0].plot(t, yv, color="k", lw=0.7, label="observed")
ax[0].fill_between(t, mean - 2 * tot, mean + 2 * tot, color=BLUE, alpha=0.3, label="ensemble ±2 sd")
ax[0].axvline(1991, color=RED, ls="--", lw=1); ax[0].text(1991.5, 318, "forecast →", color=RED, fontsize=8)
ax[0].set(ylabel="CO$_2$ (ppm)"); ax[0].legend(fontsize=7, frameon=False, loc="upper left")
ax[0].set_title("Mauna Loa CO$_2$: trained to 1990, forecast 1991-2001", fontsize=9)
ax[1].plot(t, alea, color=RED, lw=1, label="aleatoric"); ax[1].plot(t, epi, color=BLUE, lw=1, label="epistemic")
ax[1].axvline(1991, color=RED, ls="--", lw=1); ax[1].legend(fontsize=7, frameon=False, loc="upper left"); ax[1].set_title("sd (ppm)", fontsize=9)
plt.tight_layout(); fig.savefig("co2.pdf"); plt.close(fig)

yte, vnn, vc, vt = C["y_test"], C["var_nn"], C["var_const"], C["var_true"]
fig, ax = plt.subplots(figsize=(9.5, 2.6))
d = np.arange(len(yte))
ax.plot(d, yte, color=GREY, lw=0.5, label="daily return (simulated GARCH)")
ax.plot(d, vc, color=ORANGE, lw=1.4, label=f"constant VaR: {np.mean(yte < vc):.1%} violations")
ax.plot(d, vnn, color=BLUE, lw=1.0, label=f"probabilistic-network VaR: {np.mean(yte < vnn):.1%} violations")
ax.plot(d, vt, "k:", lw=0.8, label="true VaR")
ax.scatter(d[yte < vc], yte[yte < vc], color=ORANGE, s=18, zorder=4, marker="v")
ax.scatter(d[yte < vnn], yte[yte < vnn], color=BLUE, s=14, zorder=4, marker="o")
ax.set(xlabel="test day", ylabel="return (%)"); ax.legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
plt.tight_layout(); fig.savefig("var.pdf"); plt.close(fig)
with open("results_lab3.txt", "w") as fh:
    cover = np.mean(np.abs(yv[~tr] - mean[~tr]) < 1.96 * tot[~tr])
    fh.write(f"CO2: 95% coverage {cover:.2f}; epistemic sd 1990 {epi[tr][-1]:.2f}, 2001 {epi[-1]:.2f}\n")
    fh.write(f"VaR violations: const {np.mean(yte < vc):.4f}, nn {np.mean(yte < vnn):.4f}, true {np.mean(yte < vt):.4f}\n")
print("figures written")
