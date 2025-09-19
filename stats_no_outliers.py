# ==============================================
# Analysis Script - WITHOUT OUTLIERS
# ==============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis, gamma, lognorm, weibull_min, norm
from statsmodels.distributions.empirical_distribution import ECDF
from scipy.special import gamma as gamma_func
from scipy.optimize import fsolve, minimize
from numpy.linalg import inv

import os
import google.generativeai as genai

# Read API key securely from environment variable
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Missing Google API key! Please set GOOGLE_API_KEY environment variable.")

genai.configure(api_key=api_key)



# --------------------------
# Step 1: Load cleaned dataset
# --------------------------

#change the relative path which is correct on your side
df = pd.read_excel("/Users/user/Desktop/Civil_liability /venv/no_outliers.xlsx")
df.columns = ['Year', 'TownCode', 'AverageClaim']

# --------------------------
# Step 2: DESCRIPTIVE STATS
# --------------------------

desc_stats = df['AverageClaim'].describe()
_range = df['AverageClaim'].max() - df['AverageClaim'].min()
variance = df['AverageClaim'].var()
cv = df['AverageClaim'].std() / df['AverageClaim'].mean()

print("Overall Descriptive Statistics (No Outliers):")
print(desc_stats)
print(f"Range: {_range}")
print("Variance:", variance)
print(f"Coefficient of Variation: {cv}")

value = df['AverageClaim'].replace([np.inf, -np.inf], np.nan).dropna()
skewness = skew(value)
kurt = kurtosis(value)
print("Skewness:", skewness)
print("Kurtosis:", kurt)

# Histogram and Boxplot
sns.histplot(df['AverageClaim'], kde=True)
plt.title("Histogram of Average Claim (No Outliers)")
plt.show()

sns.boxplot(x=df['AverageClaim'])
plt.title("Boxplot of Average Claim (No Outliers)")
plt.show()

# --- Empirical MRL ---
def empirical_mrl(data):
    sorted_x = np.sort(data)
    n = len(sorted_x)
    mrl = []
    for i, t in enumerate(sorted_x[:-1]):
        tail = sorted_x[i:]
        mrl.append(np.mean(tail - t))
    return sorted_x[:-1], mrl

values = df['AverageClaim'].dropna().values
x, mrl = empirical_mrl(values)

plt.figure(figsize=(8,5))
plt.plot(x, mrl, marker=".")
plt.title("Empirical Mean Residual Life Plot (No Outliers)")
plt.xlabel("t")
plt.ylabel("MRL(t)")
plt.grid(True)
plt.xlim(0, 10000)
plt.show()

# Step 5: Yearly analysis
yearly_avg = df.groupby("Year")["AverageClaim"].mean().reset_index()
yearly_avg.rename(columns={"AverageClaim": "YearlyMeanClaim"}, inplace=True)

print("Yearly Averages (No Outliers):")
print(yearly_avg.head())

desc_yearly = yearly_avg["YearlyMeanClaim"].describe()
_range = yearly_avg["YearlyMeanClaim"].max() - yearly_avg["YearlyMeanClaim"].min()
cv = yearly_avg["YearlyMeanClaim"].std() / yearly_avg["YearlyMeanClaim"].mean()

print("\nDescriptive Stats of Yearly Average Claims (No Outliers):")
print(desc_yearly)
print(f"Range: {_range}")
print(f"Coefficient of Variation: {cv}")

values = yearly_avg["YearlyMeanClaim"].dropna()
print("Skewness:", skew(values, bias=False))
print("Kurtosis:", kurtosis(values, bias=False))

sns.histplot(yearly_avg["YearlyMeanClaim"], kde=True)
plt.title("Histogram of Yearly Average Claims (No Outliers)")
plt.show()

sns.boxplot(x=yearly_avg["YearlyMeanClaim"])
plt.title("Boxplot of Yearly Average Claims (No Outliers)")
plt.show()

# LEV plot
def lev_plot(data, label="Yearly Mean Claims (No Outliers)"):
    data = np.array(data)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        print("No data for LEV plot.")
        return
    sorted_data = np.sort(data)
    thresholds = np.linspace(sorted_data.min(), sorted_data.max(), 100)
    lev_values = [np.mean(np.minimum(data, t)) for t in thresholds]
    plt.figure(figsize=(8,5))
    plt.scatter(thresholds, lev_values, s=20, color="blue")
    plt.title(f"LEV Plot - {label}")
    plt.xlabel("Threshold (t)")
    plt.ylabel("LEV(t)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

lev_plot(yearly_avg["YearlyMeanClaim"])

# Empirical CDF
def empirical_cdf(data, label="Yearly Mean Claims (No Outliers)"):
    ecdf = ECDF(data)
    plt.step(ecdf.x, ecdf.y, where="post")
    plt.title(f"Empirical CDF - {label}")
    plt.xlabel("Value")
    plt.ylabel("F(x)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

empirical_cdf(yearly_avg["YearlyMeanClaim"])

# MRL Plot
def mrl_plot(data, label="Yearly Mean Claims (No Outliers)"):
    sorted_data = np.sort(data)
    thresholds = sorted_data[:-1]
    mrl_values = []
    for t in thresholds:
        excess = data[data > t] - t
        mrl_values.append(excess.mean() if len(excess) > 0 else 0)
    plt.plot(thresholds, mrl_values)
    plt.title(f"Mean Residual Life (MRL) Plot - {label}")
    plt.xlabel("Threshold (t)")
    plt.ylabel("MRL(t)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

mrl_plot(yearly_avg["YearlyMeanClaim"])
df_raw_no = df.copy()
town_avg = df_raw_no.groupby("TownCode")["AverageClaim"].mean().reset_index()
town_avg.rename(columns={"AverageClaim": "TownMeanClaim"}, inplace=True)

print("Preview of town averages:")
print(town_avg.head())

desc_town = town_avg["TownMeanClaim"].describe()
_range_town = town_avg["TownMeanClaim"].max() - town_avg["TownMeanClaim"].min()
cv_town = town_avg["TownMeanClaim"].std() / town_avg["TownMeanClaim"].mean()
skewness_town = skew(town_avg["TownMeanClaim"], bias=False)
kurt_town = kurtosis(town_avg["TownMeanClaim"], bias=False)

print("\nDescriptive Stats of Town Average Claims:")
print(desc_town)
print(f"Range: {_range_town}")
print(f"Coefficient of Variation: {cv_town}")
print(f"Skewness: {skewness_town}")
print(f"Kurtosis: {kurt_town}")


# Histogram of town average claims 
sns.histplot(town_avg["TownMeanClaim"], kde=True)
plt.title("Histogram of Town Average Claims")
plt.xlabel("Town Mean Claim")
plt.show()

# Boxplot of town average claims
sns.boxplot(x=town_avg["TownMeanClaim"])
plt.title("Boxplot of Town Average Claims")
plt.xlabel("Town Mean Claim")
plt.show()


# LEV Plot for town averages 
lev_plot(town_avg["TownMeanClaim"], label="LEV for Town Mean Claims with Outliers ")

# Empirical CDF for town averages
empirical_cdf(town_avg["TownMeanClaim"], label="Empirical CDF for Town Mean Claims with Outliers")

# MRL Plot for town averages
mrl_plot(town_avg["TownMeanClaim"], label="MRL Plot for Town Mean Claims with Outliers")



# STEP 5: AGGREGATE DATA STATISTICS AND GRAPHS

#With outlier

# ---- Aggregation ----
# Mean AverageClaim by Year & TownCode
agg_data = (
    df.groupby(["Year", "TownCode"], as_index=False)["AverageClaim"]
      .mean()
      .rename(columns={"AverageClaim": "MeanClaim"})
)

# Variance per Year & TownCode (on raw data)
var_data = (
    df.groupby(["Year", "TownCode"], as_index=False)["AverageClaim"]
      .var()
      .rename(columns={"AverageClaim": "Variance"})
)

# ---- Descriptive stats on aggregated means ----
mean_agg = agg_data["MeanClaim"].mean()
sdev = agg_data["MeanClaim"].std()
coeffvar = sdev / mean_agg

print("Mean:", mean_agg)
print("Variance:", agg_data["MeanClaim"].var())
print("SD:", sdev)
print("Coefficient of Variation:", coeffvar)

print("\nSummary stats:\n", agg_data["MeanClaim"].describe())
print("\nQuantiles:\n", agg_data["MeanClaim"].quantile([0.05, 0.1, 0.9, 0.95]))
print("Kurtosis:", kurtosis(agg_data["MeanClaim"], bias=False))
print("Skewness:", skew(agg_data["MeanClaim"], bias=False))

# ---- Plots ----

# Boxplot
sns.boxplot(y=agg_data["MeanClaim"])
plt.title("Boxplot of Average Claims (Year+Town)")
plt.show()

# Histogram
plt.hist(agg_data["MeanClaim"], bins=30, edgecolor="black")
plt.xlabel("Average Claim Amounts")
plt.ylabel("Frequency")
plt.title("Histogram of data (Year+Town)")
plt.show()

# ECDF
ecdf = ECDF(agg_data["MeanClaim"])
plt.plot(ecdf.x, ecdf.y, marker=".", linestyle="none")
plt.xlabel("Average Claim Amounts")
plt.ylabel("F_n")
plt.title("Empirical CDF (Year+Town Means)")
plt.show()

# Mean Residual Life (MRL)
def mrl(data):
    data = np.sort(data)
    mrl_values = []
    for t in data:
        exceedances = data[data > t]
        if len(exceedances) > 0:
            mrl_values.append(exceedances.mean() - t)
        else:
            mrl_values.append(np.nan)
    return data, mrl_values

x, y = mrl(agg_data["MeanClaim"])
plt.plot(x, y)
plt.xlabel("Threshold t")
plt.ylabel("Mean Excess")
plt.title("Mean Residual Life Plot (Year+Town Means)")
plt.show()

# Normal Q-Q plot
import scipy.stats as stats
stats.probplot(agg_data["MeanClaim"], dist="norm", plot=plt)
plt.title("Normal Q-Q Plot (Year+Town Means)")
plt.show()

# Kernel Density + Normal PDF
sns.kdeplot(agg_data["MeanClaim"], label="Kernel Density", fill=True)
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 200)
pdf = stats.norm.pdf(x, mean_agg, sdev)
plt.plot(x, pdf, "r--", label="Normal PDF")
plt.title("Kernel Density with Normal PDF")
plt.legend()
plt.show()

# P-P Plot
observed_cdf = np.sort(agg_data["MeanClaim"].values)
theoretical_cdf = stats.norm.cdf(observed_cdf, loc=mean_agg, scale=sdev)

plt.scatter(theoretical_cdf, np.linspace(0, 1, len(observed_cdf), endpoint=False))
plt.plot([0, 1], [0, 1], "r--")
plt.xlabel("Theoretical CDF")
plt.ylabel("Empirical CDF")
plt.title("P-P Plot (Year+Town Means)")
plt.grid(True, alpha=0.6)
plt.show()

# LEV Plot
def lev_plot(data, label="Year+Town Means"):
    data = np.array(data)
    data = data[~np.isnan(data)]  # drop NaNs

    sorted_data = np.sort(data)
    thresholds = np.linspace(sorted_data.min(), sorted_data.max(), 100)
    lev_values = [np.mean(np.minimum(data, t)) for t in thresholds]

    plt.scatter(thresholds, lev_values, s=20, color="blue")
    plt.title(f"LEV Plot - {label}")
    plt.xlabel("Threshold (t)")
    plt.ylabel("LEV(t)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

lev_plot(agg_data["MeanClaim"])


#Without outlier

#Maximum Likelihood Estimator 

from scipy.stats import gamma

data = agg_data["MeanClaim"].values

# Fit gamma: returns shape, loc, scale
# Note: scale = 1/rate
shape, loc, scale = gamma.fit(data, floc=0)  # force location = 0 for standard gamma
rate = 1/scale

print(f"Gamma MLE: shape (k) = {shape:.4f}, rate (1/scale) = {rate:.4f}")


from scipy.stats import lognorm

# Fit lognormal: returns shape (σ), loc, scale (exp(μ))
shape_ln, loc_ln, scale_ln = lognorm.fit(data, floc=0)  # force loc=0

# Parameters
sigma = shape_ln
mu = np.log(scale_ln)

print(f"Lognormal MLE: mu = {mu:.4f}, sigma = {sigma:.4f}")

from scipy.stats import weibull_min

# Fit Weibull: returns c (shape), loc, scale
c, loc_w, scale_w = weibull_min.fit(data, floc=0)  # force loc=0
rate_w = 1/scale_w

print(f"Weibull MLE: shape (c) = {c:.4f}, scale (λ) = {scale_w:.4f}, rate (1/λ) = {rate_w:.4f}")

# Method of moments

data = agg_data["MeanClaim"].values
n = len(data)
mean_x = np.mean(data)
var_x = np.var(data, ddof=1)  # sample variance
std_x = np.std(data, ddof=1)

# Gamma MoM
k_gamma = mean_x**2 / var_x
theta_gamma = var_x / mean_x
rate_gamma = 1 / theta_gamma

print(f"Gamma MoM: shape (k) = {k_gamma:.4f}, scale (θ) = {theta_gamma:.4f}, rate = {rate_gamma:.4f}")

# Lognormal MoM
sigma_ln = np.sqrt(np.log(1 + var_x / mean_x**2))
mu_ln = np.log(mean_x) - 0.5 * sigma_ln**2

print(f"Lognormal MoM: mu = {mu_ln:.4f}, sigma = {sigma_ln:.4f}")

def weibull_shape_eq(c):
    return (gamma_func(1 + 2/c) - (gamma_func(1 + 1/c))**2) - var_x/mean_x**2

c_initial = 1.5  # initial guess
c_weibull = fsolve(weibull_shape_eq, c_initial)[0]
lambda_weibull = mean_x / gamma_func(1 + 1/c_weibull)
rate_weibull = 1 / lambda_weibull

print(f"Weibull MoM: shape (c) = {c_weibull:.4f}, scale (λ) = {lambda_weibull:.4f}, rate = {rate_weibull:.4f}")

# ASYMPTOTIC COVARIANCE VARIANCE

def gamma_neglog(params, data):
    k, theta = params
    if k <= 0 or theta <= 0:
        return np.inf
    return -np.sum(gamma.logpdf(data, a=k, scale=theta))


data = agg_data["MeanClaim"].values
n = len(data)

# Initial guess using MoM
mean_x = np.mean(data)
var_x = np.var(data, ddof=1)
k0 = mean_x**2 / var_x
theta0 = var_x / mean_x
initial = np.array([k0, theta0])

res = minimize(gamma_neglog, initial, args=(data,), method="L-BFGS-B", bounds=((1e-6,None),(1e-6,None)))

k_mle, theta_mle = res.x

# Numerical Hessian
eps = np.sqrt(np.finfo(float).eps)
def grad_loglike(params):
    return approx_fprime(params, gamma_neglog, eps, data)

from numpy.linalg import inv
from scipy.optimize import approx_fprime

# Compute Hessian numerically
def hessian(f, params, epsilon=1e-5):
    n = len(params)
    hess = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            x0 = params.copy()
            x1 = params.copy()
            x2 = params.copy()
            x3 = params.copy()
            if i==j:
                x0[i] -= epsilon
                x1[i] += epsilon
                hess[i,j] = (f(x1)-2*f(params)+f(x0))/(epsilon**2)
            else:
                x0[i]-=epsilon; x0[j]-=epsilon
                x1[i]-=epsilon; x1[j]+=epsilon
                x2[i]+=epsilon; x2[j]-=epsilon
                x3[i]+=epsilon; x3[j]+=epsilon
                hess[i,j] = (f(x3)-f(x2)-f(x1)+f(x0))/(4*epsilon**2)
    return hess

hess_gamma = hessian(lambda p: -np.sum(gamma.logpdf(data, a=p[0], scale=p[1])), np.array([k_mle, theta_mle]))
vcov_gamma = inv(hess_gamma)

print("Gamma MLE: k = {:.4f}, θ = {:.4f}".format(k_mle, theta_mle))
print("Asymptotic Var-Cov matrix:\n", vcov_gamma)


def lognorm_neglog(params, data):
    mu, sigma = params
    if sigma <= 0:
        return np.inf
    return -np.sum(lognorm.logpdf(data, s=sigma, scale=np.exp(mu)))

# Initial guess using MoM
sigma0 = np.sqrt(np.log(1 + var_x/mean_x**2))
mu0 = np.log(mean_x) - 0.5*sigma0**2
res_ln = minimize(lognorm_neglog, [mu0, sigma0], args=(data,), method="L-BFGS-B", bounds=((None,None),(1e-6,None)))

mu_mle, sigma_mle = res_ln.x

hess_ln = hessian(lambda p: -np.sum(lognorm.logpdf(data, s=p[1], scale=np.exp(p[0]))), np.array([mu_mle, sigma_mle]))
vcov_ln = inv(hess_ln)

print("Lognormal MLE: mu = {:.4f}, sigma = {:.4f}".format(mu_mle, sigma_mle))
print("Asymptotic Var-Cov matrix:\n", vcov_ln)

def weibull_neglog(params, data):
    c, lam = params
    if c <= 0 or lam <= 0:
        return np.inf
    return -np.sum(weibull_min.logpdf(data, c, scale=lam))

# Initial guess using MoM approximation
from scipy.special import gamma as gamma_func
c0 = 1.2
lam0 = mean_x / gamma_func(1+1/c0)
res_w = minimize(weibull_neglog, [c0, lam0], args=(data,), method="L-BFGS-B", bounds=((1e-6,None),(1e-6,None)))

c_mle, lam_mle = res_w.x

hess_w = hessian(lambda p: -np.sum(weibull_min.logpdf(data, p[0], scale=p[1])), np.array([c_mle, lam_mle]))
vcov_w = inv(hess_w)

print("Weibull MLE: c = {:.4f}, λ = {:.4f}".format(c_mle, lam_mle))
print("Asymptotic Var-Cov matrix:\n", vcov_w)

z = norm.ppf(0.975)  # 95% CI

# MLE estimates
theta_hat_gamma = np.array([k_mle, theta_mle])
se_gamma = np.sqrt(np.diag(vcov_gamma))

ci_gamma = np.array([theta_hat_gamma - z*se_gamma, theta_hat_gamma + z*se_gamma]).T
print("Gamma 95% CI for parameters (shape, scale):")
print(ci_gamma)

theta_hat_ln = np.array([mu_mle, sigma_mle])
se_ln = np.sqrt(np.diag(vcov_ln))

ci_ln = np.array([theta_hat_ln - z*se_ln, theta_hat_ln + z*se_ln]).T
print("Lognormal 95% CI for parameters (mu, sigma):")
print(ci_ln)

theta_hat_w = np.array([c_mle, lam_mle])
se_w = np.sqrt(np.diag(vcov_w))

ci_w = np.array([theta_hat_w - z*se_w, theta_hat_w + z*se_w]).T
print("Weibull 95% CI for parameters (shape c, scale λ):")
print(ci_w)

#GOODNESS OF FITNESS

# --- Utilities ---
def safe_data(arr):
    arr = np.asarray(arr)
    arr = arr[~np.isnan(arr)]
    arr = arr[np.isfinite(arr)]
    arr = arr[arr > 0]   # use strictly positive values for these distributions
    return arr

def numeric_hessian(func, params, eps=1e-5):
    p0 = np.array(params, dtype=float)
    n = p0.size
    hess = np.zeros((n,n))
    f0 = func(p0)
    for i in range(n):
        ei = np.zeros(n); ei[i] = eps
        f_plus = func(p0 + ei)
        f_minus = func(p0 - ei)
        hess[i,i] = (f_plus - 2*f0 + f_minus) / (eps**2)
        for j in range(i+1, n):
            ej = np.zeros(n); ej[j] = eps
            f_pp = func(p0 + ei + ej)
            f_pm = func(p0 + ei - ej)
            f_mp = func(p0 - ei + ej)
            f_mm = func(p0 - ei - ej)
            hess[i,j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps**2)
            hess[j,i] = hess[i,j]
    return hess

def ad_statistic(data_sorted, cdf_vals):
    # data_sorted is sorted data, cdf_vals = F(x_i) evaluated at those x_i
    n = len(data_sorted)
    # avoid log(0)
    eps = np.finfo(float).eps
    Fi = np.clip(cdf_vals, eps, 1 - eps)
    i = np.arange(1, n+1)
    S = np.sum((2*i - 1) * (np.log(Fi) + np.log(1 - Fi[::-1])))
    A2 = -n - S / n
    return A2

# --- Prepare data ---
data = safe_data(agg_data["MeanClaim"].values)
n = len(data)
if n == 0:
    raise ValueError("No positive non-NaN data in agg_data['MeanClaim'].")

# Empirical objects
ecdf = ECDF(data)
x_grid = np.linspace(data.min(), data.max(), 500)

# -----------------------------
# Fit Gamma (force loc=0)
# -----------------------------
shape_g, loc_g, scale_g = gamma.fit(data, floc=0)   # returns (a, loc, scale)
# log-likelihood
loglik_gamma = np.sum(gamma.logpdf(data, a=shape_g, loc=0, scale=scale_g))
# Hessian of negative loglik
neglog_gamma = lambda p: -np.sum(gamma.logpdf(data, a=p[0], loc=0, scale=p[1])) if (p[0]>0 and p[1]>0) else 1e12
hess_g = numeric_hessian(neglog_gamma, [shape_g, scale_g])
vcov_g = inv(hess_g)
se_g = np.sqrt(np.diag(vcov_g))
# AIC (k = 2 parameters)
aic_g = 2*2 - 2*loglik_gamma
# KS test (use fitted cdf)
ks_g = stats.kstest(data, lambda x: gamma.cdf(x, a=shape_g, loc=0, scale=scale_g))
# AD statistic
sorted_data = np.sort(data)
cdf_vals_g = gamma.cdf(sorted_data, a=shape_g, loc=0, scale=scale_g)
ad_g = ad_statistic(sorted_data, cdf_vals_g)

# -----------------------------
# Fit Lognormal (force loc=0) -- scipy paramization: s = sigma, scale = exp(mu)
# -----------------------------
s_ln, loc_ln, scale_ln = lognorm.fit(data, floc=0)
sigma_ln = s_ln
mu_ln = np.log(scale_ln)
loglik_ln = np.sum(lognorm.logpdf(data, s=sigma_ln, loc=0, scale=scale_ln))
neglog_ln = lambda p: -np.sum(lognorm.logpdf(data, s=p[1], loc=0, scale=np.exp(p[0]))) if p[1]>0 else 1e12
hess_ln = numeric_hessian(neglog_ln, [mu_ln, sigma_ln])
vcov_ln = inv(hess_ln)
se_ln = np.sqrt(np.diag(vcov_ln))
aic_ln = 2*2 - 2*loglik_ln
ks_ln = stats.kstest(data, lambda x: lognorm.cdf(x, s=sigma_ln, loc=0, scale=scale_ln))
cdf_vals_ln = lognorm.cdf(sorted_data, s=sigma_ln, loc=0, scale=scale_ln)
ad_ln = ad_statistic(sorted_data, cdf_vals_ln)

# -----------------------------
# Fit Weibull (weibull_min) force loc=0
# -----------------------------
c_w, loc_w, scale_w = weibull_min.fit(data, floc=0)  # c shape, scale
loglik_w = np.sum(weibull_min.logpdf(data, c_w, loc=0, scale=scale_w))
neglog_w = lambda p: -np.sum(weibull_min.logpdf(data, p[0], loc=0, scale=p[1])) if (p[0]>0 and p[1]>0) else 1e12
hess_w = numeric_hessian(neglog_w, [c_w, scale_w])
vcov_w = inv(hess_w)
se_w = np.sqrt(np.diag(vcov_w))
aic_w = 2*2 - 2*loglik_w
ks_w = stats.kstest(data, lambda x: weibull_min.cdf(x, c_w, loc=0, scale=scale_w))
cdf_vals_w = weibull_min.cdf(sorted_data, c_w, loc=0, scale=scale_w)
ad_w = ad_statistic(sorted_data, cdf_vals_w)

# --- Print summary table ---
def print_fit_summary(name, params, se, loglik, aic, ks, ad, param_names):
    print(f"--- {name} fit ---")
    for p, s, nm in zip(params, se, param_names):
        ci_lo = p - 1.96*s
        ci_hi = p + 1.96*s
        prec = 1.0/s if s>0 else np.nan
        print(f"{nm}: est = {p:.6g}, SE = {s:.6g}, 95% CI = [{ci_lo:.6g}, {ci_hi:.6g}], precision = {prec:.6g}")
    print(f"LogLik = {loglik:.6g}, AIC(k=2) = {aic:.6g}")
    print(f"KS statistic = {ks.statistic:.6g}, p-value = {ks.pvalue:.6g}")
    print(f"AD statistic = {ad:.6g} (no direct p-value computed here)\n")

print_fit_summary("Gamma (shape k, scale θ)", [shape_g, scale_g], se_g, loglik_gamma, aic_g, ks_g, ad_g, ["k (shape)","θ (scale)"])
print_fit_summary("Lognormal (mu, sigma)", [mu_ln, sigma_ln], se_ln, loglik_ln, aic_ln, ks_ln, ad_ln, ["mu","sigma"])
print_fit_summary("Weibull (c shape, λ scale)", [c_w, scale_w], se_w, loglik_w, aic_w, ks_w, ad_w, ["c (shape)","λ (scale)"])

# -----------------------------
# PLOTS (1..10 + QQs)
# -----------------------------
plt.rcParams.update({'figure.max_open_warning': 0})

# (1) Empirical & Fitted PDF (all three overlaid)
plt.figure(figsize=(8,5))
sns.histplot(data, bins=30, stat="density", kde=False, color="lightgray", label="Empirical (hist)")
# KDE for smoother empirical pdf
sns.kdeplot(data, bw_adjust=1, label="Empirical KDE", fill=False)
# fitted PDFs
plt.plot(x_grid, gamma.pdf(x_grid, a=shape_g, loc=0, scale=scale_g), 'r-', label="Gamma PDF")
plt.plot(x_grid, lognorm.pdf(x_grid, s=sigma_ln, loc=0, scale=scale_ln), 'b--', label="Lognormal PDF")
plt.plot(x_grid, weibull_min.pdf(x_grid, c_w, loc=0, scale=scale_w), 'g:', label="Weibull PDF")
plt.xlabel("MeanClaim")
plt.ylabel("Density")
plt.title("Empirical (KDE) & Fitted PDFs (Gamma, Lognormal, Weibull)")
plt.legend()
plt.show()

# (2) Density function of aggregate claims with Gamma (empirical KDE + fitted)
plt.figure(figsize=(7,4))
sns.kdeplot(data, label="Empirical KDE", fill=True)
plt.plot(x_grid, gamma.pdf(x_grid, a=shape_g, loc=0, scale=scale_g), 'r-', label="Gamma PDF (fitted)")
plt.title("Density - Gamma fit")
plt.legend()
plt.show()

# (3) Density function with Lognormal
plt.figure(figsize=(7,4))
sns.kdeplot(data, label="Empirical KDE", fill=True)
plt.plot(x_grid, lognorm.pdf(x_grid, s=sigma_ln, loc=0, scale=scale_ln), 'b--', label="Lognormal PDF (fitted)")
plt.title("Density - Lognormal fit")
plt.legend()
plt.show()

# (4) Density function with Weibull
plt.figure(figsize=(7,4))
sns.kdeplot(data, label="Empirical KDE", fill=True)
plt.plot(x_grid, weibull_min.pdf(x_grid, c_w, loc=0, scale=scale_w), 'g:', label="Weibull PDF (fitted)")
plt.title("Density - Weibull fit")
plt.legend()
plt.show()

# Helper for PP & QQ & CDF plots
def pp_plot(data, cdf_func, title):
    sorted_data = np.sort(data)
    emp_cdf = np.arange(1, len(sorted_data)+1) / (len(sorted_data)+1)
    theo_cdf = cdf_func(sorted_data)
    plt.figure(figsize=(5,5))
    plt.scatter(theo_cdf, emp_cdf, s=20)
    plt.plot([0,1],[0,1],'r--')
    plt.xlabel("Theoretical CDF")
    plt.ylabel("Empirical CDF")
    plt.title("P-P Plot: " + title)
    plt.grid(True)
    plt.show()

def cdf_compare_plot(data, cdf_func, x_grid, title):
    ecdf = ECDF(data)
    plt.figure(figsize=(7,4))
    plt.step(ecdf.x, ecdf.y, where="post", label="Empirical CDF")
    plt.plot(x_grid, cdf_func(x_grid), label="Fitted CDF")
    plt.title("Empirical vs Fitted CDF - " + title)
    plt.xlabel("MeanClaim")
    plt.ylabel("CDF")
    plt.legend()
    plt.show()

def qq_plot_parametric(data, ppf_func, title):
    sorted_data = np.sort(data)
    probs = (np.arange(1, len(sorted_data)+1) - 0.5) / len(sorted_data)
    theo_q = ppf_func(probs)
    plt.figure(figsize=(5,5))
    plt.scatter(theo_q, sorted_data, s=20)
    min_q = min(theo_q.min(), sorted_data.min())
    max_q = max(theo_q.max(), sorted_data.max())
    plt.plot([min_q, max_q], [min_q, max_q], 'r--')
    plt.xlabel("Theoretical Quantiles")
    plt.ylabel("Empirical Quantiles")
    plt.title("Q-Q Plot: " + title)
    plt.grid(True)
    plt.show()

# (5) P-P plot Gamma
pp_plot(data, lambda x: gamma.cdf(x, a=shape_g, loc=0, scale=scale_g), "Gamma")

# (6) P-P plot Lognormal
pp_plot(data, lambda x: lognorm.cdf(x, s=sigma_ln, loc=0, scale=scale_ln), "Lognormal")

# (7) P-P plot Weibull
pp_plot(data, lambda x: weibull_min.cdf(x, c_w, loc=0, scale=scale_w), "Weibull")

# (8) CDF Empirical vs Fitted - Gamma
cdf_compare_plot(data, lambda x: gamma.cdf(x, a=shape_g, loc=0, scale=scale_g), x_grid, "Gamma")

# (9) CDF Empirical vs Fitted - Lognormal
cdf_compare_plot(data, lambda x: lognorm.cdf(x, s=sigma_ln, loc=0, scale=scale_ln), x_grid, "Lognormal")

# (10) CDF Empirical vs Fitted - Weibull
cdf_compare_plot(data, lambda x: weibull_min.cdf(x, c_w, loc=0, scale=scale_w), x_grid, "Weibull")

# QQ plots for each
qq_plot_parametric(data, lambda p: gamma.ppf(p, a=shape_g, loc=0, scale=scale_g), "Gamma")
qq_plot_parametric(data, lambda p: lognorm.ppf(p, s=sigma_ln, loc=0, scale=scale_ln), "Lognormal")
qq_plot_parametric(data, lambda p: weibull_min.ppf(p, c_w, loc=0, scale=scale_w), "Weibull")

# -----------------------------
# Stat tests already computed above (KS/AD). Print more nicely
# -----------------------------
print("==== goodness-of-fit summary ====")
print("Gamma:    KS stat = {:.6g}, p = {:.6g}, AD stat = {:.6g}, AIC = {:.6g}".format(ks_g.statistic, ks_g.pvalue, ad_g, aic_g))
print("Lognorm:  KS stat = {:.6g}, p = {:.6g}, AD stat = {:.6g}, AIC = {:.6g}".format(ks_ln.statistic, ks_ln.pvalue, ad_ln, aic_ln))
print("Weibull:  KS stat = {:.6g}, p = {:.6g}, AD stat = {:.6g}, AIC = {:.6g}".format(ks_w.statistic, ks_w.pvalue, ad_w, aic_w))

# --------------------------
# Step 7: Gemini LLM Distribution Summary for Aggregate Data
# --------------------------
model = genai.GenerativeModel("gemini-1.5-flash")


def get_distribution_summary(data, fitted_params, filename="distribution_report.txt"):
    """
    Generate a distribution summary report using Gemini and save to txt file.
    """
    prompt = f"""
    I have the following dataset and fitted distribution parameters:

    Data summary:
    {data.describe()}

    Fitted parameters:
    {fitted_params}

    Please create a professional statistical summary report that includes:
    - Best fitting distribution(s)
    - Their parameters and confidence intervals
    - Goodness-of-fit metrics
    - Practical interpretation for actuarial / civil liability analysis
    """

    response = model.generate_content(prompt)

    # Save the report
    with open(filename, "w") as f:
        f.write(response.text)

    print(f"Report saved to {filename}")
    return response.text


def get_agg_distribution_summary(data, fitted_params, filename="agg_distribution_report.txt"):
    """
    Generate an aggregate distribution summary report using Gemini.
    """
    prompt = f"""
    I have the following aggregate data and fitted distribution parameters:

    Aggregate Data Summary:
    {data.describe()}

    Fitted parameters:
    {fitted_params}

    Please produce a concise and clear statistical report covering:
    - Best fitting aggregate distribution(s)
    - Parameter estimates + confidence intervals
    - Goodness-of-fit statistics (KS, AD, AIC, etc.)
    - Insights for actuarial/civil liability applications
    """

    response = model.generate_content(prompt)

    # Save to file
    with open(filename, "w") as f:
        f.write(response.text)

    print(f"Aggregate report saved to {filename}")
    return response.text


if __name__ == "__main__":
    # Example usage (replace with your actual data)
    sample_data = pd.Series([120, 135, 140, 160, 155, 170, 180, 200])
    fitted_params = {
        "Weibull": {"shape": 3.9, "scale": 154.3, "loglik": -967.9, "AIC": 1939.9},
        "Gamma": {"shape": 5.1, "scale": 30.2, "loglik": -966.2, "AIC": 1933.7},
    }

    # Generate reports
    get_distribution_summary(sample_data, fitted_params, filename="dist_report.txt")
    get_agg_distribution_summary(sample_data, fitted_params, filename="agg_report.txt")
