# How long can we afford to wait? Risk-calibrated bearing replacement from fuzzy hazard rules

Code, results and full mathematical demonstration for the paper

> L. Chalkhane, M. Hamlich, S. Ventura Soto. *How long can we afford to wait? Risk-calibrated bearing replacement from fuzzy hazard rules.* Submitted to SADASC 2027 (Springer CCIS).

The method answers a maintenance planner's question directly: **given the current condition of a bearing, how long can replacement be postponed while the probability of failure stays below a limit $\rho$?** A Takagi–Sugeno fuzzy rule base turns three vibration indicators into a blended hazard curve, and the **maximum affordable wait** $\bar h_t$ is obtained from it in closed form.

---

## Contents

1. [Repository structure](#1-repository-structure)
2. [Installation](#2-installation)
3. [Reproducing the results](#3-reproducing-the-results)
4. [Mathematical demonstration](#4-mathematical-demonstration)
   - 4.1 [Condition indicators](#41-condition-indicators)
   - 4.2 [Membership functions and rule firing strengths](#42-membership-functions-and-rule-firing-strengths)
   - 4.3 [Rule hazards and blended hazard](#43-rule-hazards-and-blended-hazard)
   - 4.4 [Cumulative hazard and failure probability](#44-cumulative-hazard-and-failure-probability)
   - 4.5 [Maximum affordable wait](#45-maximum-affordable-wait)
   - 4.6 [Proposition 1: existence and uniqueness](#46-proposition-1-existence-and-uniqueness)
   - 4.7 [Proposition 2: closed form with the Lambert W function](#47-proposition-2-closed-form-with-the-lambert-w-function)
   - 4.8 [Proposition 3: monotonicity](#48-proposition-3-monotonicity)
   - 4.9 [Corollary: monotonicity in an indicator](#49-corollary-monotonicity-in-an-indicator)
   - 4.10 [Proposition 4: continuity (fuzzy) versus jumps (crisp)](#410-proposition-4-continuity-fuzzy-versus-jumps-crisp)
   - 4.11 [Worked numerical example](#411-worked-numerical-example)
   - 4.12 [Maximum-likelihood fitting](#412-maximum-likelihood-fitting)
   - 4.13 [Evaluation quantities](#413-evaluation-quantities)
5. [Notation](#5-notation)
6. [Citation](#6-citation)

---

## 1. Repository structure

```
fuzzy_bearing/
├── modal_step1.py             # Step 1: download XJTU-SY and PRONOSTIA (phmd) on Modal, extract snapshot features
├── run_step1_modal.ps1        # PowerShell launcher for step 1
├── modal_step1b_fulltest.py   # Step 1b: complete PRONOSTIA test recordings (run to failure)
├── step2_indicators.py        # Step 2: abnormality, trend and persistence indicators
├── step3_fit.py               # Step 3: leave-one-bearing-out fits (fuzzy, crisp, Weibull, Weibull PH)
├── step4_evaluate.py          # Step 4: ablation, coverage, replacement policy, bootstrap
├── step5_cost.py              # Step 5: long-run cost per operating hour, break-even ratios
├── step6_pronostia.py         # Step 6: external test on PRONOSTIA (frozen and recalibrated)
├── step7_pooled.py            # Step 7: pooled paired bootstrap over 26 bearings
├── step8_figures.py           # Step 8: figures of the paper
├── results_fuzzy/             # CSV results and figures produced by steps 1–8
└── docs/                      # Demonstration (Boards 1–8) and network diagram
```

Raw datasets are not stored in the repository. They are downloaded by step 1.

## 2. Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install numpy pandas scipy matplotlib modal phmd
```

Step 1 runs on [Modal](https://modal.com) because loading the datasets needs about 19 GB of RAM. Run `modal setup` once to log in.

## 3. Reproducing the results

Run the steps in order from the project folder:

```bash
# 1. Download the data and extract features (on Modal)
.\run_step1_modal.ps1            # or: modal run modal_step1.py
modal run modal_step1b_fulltest.py

# 2–8. Local analysis
python step2_indicators.py
python step3_fit.py
python step4_evaluate.py
python step5_cost.py
python step6_pronostia.py --test full_test
python step7_pooled.py
python step8_figures.py
```

All outputs are written to `results_fuzzy/`. The figures of the paper are in `results_fuzzy/figures/`.

**Notes on the data.**

- The XJTU-SY reader of `phmd` overwrites the vertical channel with the horizontal one, so the raw files are read directly.
- The official PRONOSTIA test recordings stop before failure. Step 1b uses the complete recordings. They agree with the truncated ones over their common part and, for 10 of the 11 test bearings, with the official remaining life. Bearing1_4 continues for 289 snapshots after the cut-off, whereas its official remaining life implies 34; results are reported with and without it.

---

## 4. Mathematical demonstration

This section gives the complete derivation behind the method, with full proofs of the four propositions stated in the paper and one additional corollary. Time is in hours unless stated otherwise.

### 4.1 Condition indicators

At each decision time $t$ (one per minute), the RMS of each vibration channel $c \in \{H, V\}$ is smoothed with the median of the last three snapshots, which gives $x_t^{c}$. Each channel is compared with its own healthy level $m^{c}$, the median of $x^{c}$ over minutes 5–20 of the bearing's life. If that window is unstable (coefficient of variation above 0.2), or its level is more than three times the level of the other bearings under the same operating condition, the median healthy level of that condition is used instead.

The **degradation ratio** is the larger of the two channel ratios:

$$
r_t = \max\left( \frac{x_t^{H}}{m^{H}},\ \frac{x_t^{V}}{m^{V}} \right).
$$

Three indicators are computed from it.

**Abnormality** is the logarithm of the ratio, rescaled and clipped to $[0, 1]$:

$$
\tilde A_t = \min\left\{1,\ \max\left\{0,\ \frac{\ln r_t}{\ln 10}\right\}\right\}.
$$

It equals 0 at the healthy level, $\ln 2/\ln 10 \approx 0.30$ at twice that level, $\ln 5/\ln 10 \approx 0.70$ at five times, and 1 at ten times.

**Trend** $T_t$ is the least-squares slope of $\ln r$ over the last 10 minutes, expressed per hour. With $u_i$ the time stamps (in hours) of the $n$ snapshots in the window and $\bar u$ their mean,

$$
T_t = \frac{\sum_i (u_i - \bar u)\,\ln r_{u_i}}{\sum_i (u_i - \bar u)^2}.
$$

**Persistence** $P_t$ is the share of the last 10 minutes in which the ratio exceeds 1.25:

$$
P_t = \frac{1}{n} \sum_{i} \mathbf 1\{ r_{u_i} > 1.25 \}.
$$

No indicator uses failure times.

### 4.2 Membership functions and rule firing strengths

Each input has three linguistic labels with index $k \in \{0, 1, 2\}$.

**Abnormality and persistence** ($x \in [0,1]$) use triangular memberships centred at 0, 0.5 and 1:

$$
\mu_0(x) = \max(0,\, 1 - 2x), \qquad
\mu_1(x) = \max(0,\, 1 - |2x - 1|), \qquad
\mu_2(x) = \max(0,\, 2x - 1).
$$

**Trend** uses a rising membership calibrated on healthy data of the development set, with $T_{95} = 0.6546$ h⁻¹ (95th percentile of the healthy trend) and $3T_{99} = 3.4801$ h⁻¹ (three times its 99th percentile):

$$
\mu_{\text{rise}}(T) = \min\left\{1,\ \max\left\{0,\ \frac{T - T_{95}}{3T_{99} - T_{95}}\right\}\right\},
$$

$$
\mu_0^{T}(T) = \mu_{\text{rise}}(-T) \ \ \text{(falling)}, \qquad
\mu_2^{T}(T) = \mu_{\text{rise}}(T) \ \ \text{(rising)}, \qquad
\mu_1^{T}(T) = 1 - \mu_0^{T}(T) - \mu_2^{T}(T) \ \ \text{(stable)}.
$$

**Each partition sums to one.** For the triangular partition, on $[0, 0.5]$ we have $\mu_0 + \mu_1 = (1 - 2x) + 2x = 1$ and $\mu_2 = 0$; on $[0.5, 1]$, $\mu_1 + \mu_2 = (2 - 2x) + (2x - 1) = 1$ and $\mu_0 = 0$. For trend, the stable membership is defined as the remainder, and it is non-negative because $\mu_{\text{rise}}(T)$ and $\mu_{\text{rise}}(-T)$ are never both positive (since $T_{95} > 0$).

A rule $r$ is a triple of labels $(k_A, k_T, k_P) \in \{0,1,2\}^3$, so there are 27 rules. Its **firing strength** is the product of memberships:

$$
w_r(t) = \mu_{k_A}(\tilde A_t)\ \mu^{T}_{k_T}(T_t)\ \mu_{k_P}(P_t).
$$

Because each partition sums to one, the firing strengths also sum to one:

$$
\sum_{r} w_r(t) = \Big(\sum_{k} \mu_k(\tilde A_t)\Big)\Big(\sum_{k} \mu^{T}_k(T_t)\Big)\Big(\sum_{k} \mu_k(P_t)\Big) = 1 \cdot 1 \cdot 1 = 1.
$$

### 4.3 Rule hazards and blended hazard

Each rule carries a hazard curve over the remaining time $s \ge 0$, with a transient part that decays with a time constant $\tau > 0$ common to all rules, and a constant persistent part:

$$
\lambda_r(s) = a_r\, e^{-s/\tau} + b_r .
$$

The logarithms of both parts depend linearly on the label indices:

$$
\ln a_r = \alpha_0 + \alpha_A k_A + \alpha_T k_T + \alpha_P k_P, \qquad
\ln b_r = \delta_0 + \delta_A k_A + \delta_T k_T + \delta_P k_P .
$$

This needs 9 parameters ($\alpha_0, \dots, \alpha_P$, $\delta_0, \dots, \delta_P$ and $\tau$) instead of 54 free rule outputs.

Operating conditions enter through a **load–speed factor** that follows the bearing life law (life $\propto 1/(nF^3)$), with shaft speed $n$, radial load $F$, reference condition $n_0 = 2250$ rpm, $F_0 = 11$ kN and a fitted exponent $\gamma$:

$$
f(n, F) = \frac{n}{n_0}\left(\frac{F}{F_0}\right)^{\gamma}.
$$

The model has 10 parameters $\boldsymbol\theta = (\alpha_0, \alpha_A, \alpha_T, \alpha_P, \delta_0, \delta_A, \delta_T, \delta_P, \tau, \gamma)$.

The **blended hazard** is the firing-strength-weighted sum of the rule hazards, multiplied by the factor:

$$
\lambda_t(s) = f(n,F) \sum_{r} w_r(t)\, \lambda_r(s)
= f(n,F)\left( a_t\, e^{-s/\tau} + b_t \right),
\qquad a_t = \sum_r w_r(t)\, a_r, \quad b_t = \sum_r w_r(t)\, b_r .
$$

The second equality holds because $\tau$ is common to all rules, so $e^{-s/\tau}$ can be taken out of the sum. The blended hazard therefore keeps the two-part form of a single rule.

**Positivity.** Since $a_r = e^{\ln a_r} > 0$, $b_r = e^{\ln b_r} > 0$, and the firing strengths are non-negative and sum to one, $a_t$ and $b_t$ are convex combinations of positive numbers:

$$
a_t > 0, \qquad b_t > 0 \qquad \text{at every decision point.}
$$

From here on, $f(n, F) > 0$ is absorbed into $a_t$ and $b_t$, which keeps them positive.

### 4.4 Cumulative hazard and failure probability

Integrating the blended hazard over a wait $h \ge 0$:

$$
H_t(h) = \int_0^{h} \lambda_t(s)\, ds
= \int_0^{h} \left( a_t e^{-s/\tau} + b_t \right) ds
= a_t \tau \left(1 - e^{-h/\tau}\right) + b_t h .
$$

The probability of failure within the wait $h$ follows from the survival function $S_t(h) = e^{-H_t(h)}$:

$$
p_t(h) = 1 - e^{-H_t(h)} .
$$

### 4.5 Maximum affordable wait

For a risk limit $0 < \rho < 1$ chosen by the plant (here $\rho = 6\%$), the maximum affordable wait is the longest wait whose failure probability does not exceed $\rho$:

$$
\bar h_t = \max\left\{ h \ge 0 : p_t(h) \le \rho \right\}.
$$

**Equivalent condition on the cumulative hazard.** The map $x \mapsto 1 - e^{-x}$ is strictly increasing, so

$$
p_t(h) \le \rho
\iff e^{-H_t(h)} \ge 1 - \rho
\iff H_t(h) \le c, \qquad c = -\ln(1 - \rho) > 0 .
$$

For $\rho = 6\%$, $c = -\ln 0.94 \approx 0.061875$. The affordable wait is therefore the solution of

$$
H_t(\bar h_t) = c .
$$

### 4.6 Proposition 1: existence and uniqueness

> **Proposition 1.** If $b_t > 0$, the equation $H_t(h) = c$ has exactly one solution $\bar h_t$, which is strictly positive, and $p_t(h) \le \rho$ if and only if $h \le \bar h_t$.

**Proof.**

1. *Start value.* $H_t(0) = a_t \tau (1 - 1) + 0 = 0 < c$.
2. *Strict increase.* $H_t$ is continuous and differentiable on $[0, \infty)$, with
   $$H_t'(h) = \lambda_t(h) = a_t e^{-h/\tau} + b_t \ \ge\ b_t > 0 .$$
3. *Unboundedness.* Since $a_t \tau (1 - e^{-h/\tau}) \ge 0$, we have $H_t(h) \ge b_t h$, which tends to $+\infty$. Take $h_1 = 2c/b_t$; then $H_t(h_1) \ge 2c > c$.
4. *Existence.* $H_t$ is continuous on $[0, h_1]$ with $H_t(0) < c < H_t(h_1)$. By the intermediate value theorem, there is $\bar h_t \in (0, h_1)$ with $H_t(\bar h_t) = c$. In particular $\bar h_t > 0$.
5. *Uniqueness.* A strictly increasing function takes each value at most once.
6. *Equivalence.* Because $H_t$ is strictly increasing, $H_t(h) \le c = H_t(\bar h_t)$ exactly when $h \le \bar h_t$. With §4.5, $p_t(h) \le \rho \iff h \le \bar h_t$. This also shows that $\bar h_t$ is the maximum in its definition. $\blacksquare$

**Interpretation.** A replacement window of length $h$ keeps the failure probability within $\rho$ exactly when $h \le \bar h_t$.

**Why the persistent hazard matters.** If $b_t = 0$, then $H_t(h) = a_t \tau (1 - e^{-h/\tau})$ increases towards the finite limit $a_t \tau$. When $a_t \tau \le c$, the risk never reaches $\rho$ and the "affordable wait" would be infinite. A positive persistent hazard guarantees a finite wait, and §4.3 shows that $b_t > 0$ always holds in this model.

### 4.7 Proposition 2: closed form with the Lambert W function

The Lambert $W$ function is defined by $W(x)\, e^{W(x)} = x$. For $x > 0$, the equation $w e^{w} = x$ has exactly one real solution, and it is positive: for $w \le 0$, $w e^{w} \le 0 < x$, while on $(0, \infty)$ the function $w e^{w}$ is continuous and strictly increasing from 0 to $\infty$. This solution is the principal branch $W_0(x)$.

> **Proposition 2.** Let $A = \dfrac{c - a_t \tau}{b_t}$ and $B = \dfrac{a_t \tau}{b_t}$. Then
> $$\bar h_t = A + \tau\, W_0\!\left( \frac{B}{\tau}\, e^{-A/\tau} \right).$$

**Proof.**

*Step 1: isolate the linear term.* From $H_t(h) = c$:

$$
a_t \tau - a_t \tau\, e^{-h/\tau} + b_t h = c
\quad\Longrightarrow\quad
h = \frac{c - a_t \tau}{b_t} + \frac{a_t \tau}{b_t}\, e^{-h/\tau} = A + B\, e^{-h/\tau}.
$$

*Step 2: shift the variable.* Put $y = h - A$. Then

$$
y = B\, e^{-(A + y)/\tau} = B\, e^{-A/\tau}\, e^{-y/\tau}.
$$

*Step 3: reach the form $w e^{w}$.* Multiply both sides by $\tau^{-1} e^{y/\tau}$:

$$
\frac{y}{\tau}\, e^{y/\tau} = \frac{B}{\tau}\, e^{-A/\tau} =: x .
$$

*Step 4: apply $W$.* Since $a_t, b_t, \tau > 0$, we have $B > 0$ and hence $x > 0$. The unique real solution of $w e^{w} = x$ with $w = y/\tau$ is $w = W_0(x)$. Therefore $y = \tau W_0(x)$ and

$$
\bar h_t = A + \tau\, W_0(x). \qquad \blacksquare
$$

**Remarks.**

- $A$ is negative when $a_t \tau > c$, i.e. when the transient hazard alone exceeds the risk budget. The formula remains valid, and $\bar h_t > 0$ by Proposition 1.
- The wait is computed exactly at every decision point, without numerical search (e.g. `scipy.special.lambertw(x).real`).

### 4.8 Proposition 3: monotonicity

> **Proposition 3.** $\bar h_t$ decreases strictly in both $a_t$ and $b_t$:
> $$\frac{\partial \bar h_t}{\partial a_t} = -\frac{\tau\left(1 - e^{-\bar h_t/\tau}\right)}{\lambda_t(\bar h_t)} < 0, \qquad \frac{\partial \bar h_t}{\partial b_t} = -\frac{\bar h_t}{\lambda_t(\bar h_t)} < 0 .$$

**Proof.** Define

$$
G(h, a, b) = a \tau \left(1 - e^{-h/\tau}\right) + b h - c ,
$$

so that $G(\bar h_t, a_t, b_t) = 0$. $G$ is continuously differentiable, with partial derivatives

$$
\frac{\partial G}{\partial h} = a e^{-h/\tau} + b = \lambda_t(h) > 0, \qquad
\frac{\partial G}{\partial a} = \tau\left(1 - e^{-h/\tau}\right), \qquad
\frac{\partial G}{\partial b} = h .
$$

Since $\partial G/\partial h$ never vanishes on $a, b > 0$, the implicit function theorem shows that $\bar h_t$ is a continuously differentiable function of $(a_t, b_t)$, with

$$
\frac{\partial \bar h_t}{\partial a_t} = -\frac{\partial G/\partial a}{\partial G/\partial h}, \qquad
\frac{\partial \bar h_t}{\partial b_t} = -\frac{\partial G/\partial b}{\partial G/\partial h},
$$

which gives the stated formulas. Every factor is positive: $\lambda_t(\bar h_t) > 0$, $\tau > 0$, $1 - e^{-\bar h_t/\tau} > 0$ because $\bar h_t > 0$, and $\bar h_t > 0$. Both derivatives are therefore strictly negative. $\blacksquare$

**Interpretation.** Any increase in the transient or the persistent part of the blended hazard shortens the affordable wait.

### 4.9 Corollary: monotonicity in an indicator

> **Corollary.** Fix two of the three indicators. If the fitted coefficients of the third input are non-negative (for abnormality: $\alpha_A \ge 0$ and $\delta_A \ge 0$), the affordable wait is non-increasing in that input.

**Proof.** Take abnormality; the argument for the other inputs is identical. With trend and persistence fixed, the product structure of the firing strengths and the log-linear rule hazards give

$$
a_t = C_a \sum_{k=0}^{2} \mu_k(\tilde A_t)\, e^{\alpha_A k}, \qquad
b_t = C_b \sum_{k=0}^{2} \mu_k(\tilde A_t)\, e^{\delta_A k},
$$

where $C_a, C_b > 0$ collect the factors that do not depend on $\tilde A_t$. View $(\mu_0, \mu_1, \mu_2)$ as a probability distribution over the labels $k$. Its cumulative sums $\mu_0$ and $\mu_0 + \mu_1 = 1 - \mu_2$ are non-increasing in the input, so the distribution shifts towards higher labels as the input increases (first-order stochastic dominance). The same holds for trend, since $\mu_{\text{rise}}(T)$ is non-decreasing and $\mu_{\text{rise}}(-T)$ non-increasing in $T$. When $\alpha_A, \delta_A \ge 0$, the functions $k \mapsto e^{\alpha_A k}$ and $k \mapsto e^{\delta_A k}$ are non-decreasing, so their expectations under this distribution, and hence $a_t$ and $b_t$, are non-decreasing in $\tilde A_t$. By Proposition 3, $\bar h_t$ is non-increasing in $\tilde A_t$. $\blacksquare$

**Note on the fitted model.** In the fitted rule base, the persistence effect is negative: at a given abnormality, higher persistence lengthens the wait (see the rule map in `results_fuzzy/figures/`). The corollary therefore applies to abnormality and trend, but not to persistence. The Weibull proportional hazards baseline shows the same persistence effect.

### 4.10 Proposition 4: continuity (fuzzy) versus jumps (crisp)

> **Proposition 4.** In the fuzzy rule base, $\bar h_t$ is a continuous function of the indicators $(\tilde A_t, T_t, P_t)$. In the crisp rule base, $\bar h_t$ is piecewise constant, takes at most 27 values per operating condition, and jumps where the winning rule changes.

**Proof.**

*Fuzzy rule base.* All membership functions are continuous (piecewise linear), so each firing strength $w_r(t)$, a product of continuous functions, is continuous in the indicators. Then $a_t = \sum_r w_r(t) a_r$ and $b_t = \sum_r w_r(t) b_r$ are finite linear combinations of continuous functions, hence continuous. By the proof of Proposition 3, $\bar h_t$ is a continuous function of $(a_t, b_t)$. As a composition of continuous functions, $\bar h_t$ is continuous in the indicators.

*Crisp rule base.* Each input is assigned to its single label of maximum membership, so exactly one rule fires, with weight 1, and $(a_t, b_t) = (a_r, b_r)$ for that rule. For a given operating condition, $\bar h_t$ can therefore take at most 27 values, one per rule, and it is constant between class boundaries. At a boundary where the winning rule changes from $r$ to $r'$, the one-sided limits are $\bar h^{(r)}$ and $\bar h^{(r')}$. By Proposition 3, these differ whenever $(a_r, b_r)$ and $(a_{r'}, b_{r'})$ are ordered in the same direction in both coordinates, which is the case for two rules that differ in one label when the corresponding coefficients are non-zero and of the same sign. The crisp wait therefore jumps at such boundaries. $\blacksquare$

**Note.** Continuity is a property in the indicators, not in time. On real data, noisy indicators can still make the fuzzy wait vary from minute to minute (see the stability results in the paper).

### 4.11 Worked numerical example

Take a blended hazard (in h⁻¹, time in hours) with

$$
a_t = 0.010, \qquad \tau = 4, \qquad b_t = 0.002, \qquad \rho = 6\% .
$$

| Quantity | Formula | Value |
|---|---|---|
| Risk constant | $c = -\ln(1 - 0.06)$ | 0.061875 |
| $A$ | $(c - a_t\tau)/b_t = (0.061875 - 0.04)/0.002$ | 10.9377 |
| $B$ | $a_t\tau/b_t = 0.04/0.002$ | 20 |
| Argument of $W$ | $x = (B/\tau)\,e^{-A/\tau} = 5\,e^{-2.7344}$ | 0.32466 |
| Lambert $W$ | $W_0(0.32466)$ | 0.25227 |
| **Affordable wait** | $\bar h_t = A + \tau W_0(x)$ | **11.95 h** |

**Check.** $H_t(11.947) = 0.04\,(1 - e^{-2.9867}) + 0.002 \times 11.947 = 0.03798 + 0.02389 = 0.061875 = c$, so $p_t(\bar h_t) = 1 - e^{-c} = 6.00\%$.

**Sensitivity (Proposition 3).** At this point, $\lambda_t(\bar h_t) = 0.010\, e^{-2.9867} + 0.002 = 0.002504$ h⁻¹, so

$$
\frac{\partial \bar h_t}{\partial a_t} \approx -1517\ \text{h}^2, \qquad
\frac{\partial \bar h_t}{\partial b_t} \approx -4770\ \text{h}^2 .
$$

Raising the transient hazard by 0.001 h⁻¹ shortens the wait by about 1.5 h; raising the persistent hazard by 0.0001 h⁻¹ shortens it by about 0.48 h.

### 4.12 Maximum-likelihood fitting

All bearings are run to failure, so every decision point $t$ of bearing $j$ has an observed remaining life $L_t$. Under the model, the density of failure at $L_t$ is $\lambda_t(L_t)\, e^{-H_t(L_t)}$, so each point contributes the log-likelihood

$$
\ell_t(\boldsymbol\theta) = \ln \lambda_t(L_t) - H_t(L_t).
$$

To prevent long-lived bearings (with many decision points) from dominating, each bearing receives the same total weight:

$$
\mathcal L(\boldsymbol\theta) = \sum_{j} \frac{1}{N_j} \sum_{t \in \mathcal T_j} \Big[ \ln \lambda_t(L_t) - H_t(L_t) \Big],
$$

where $\mathcal T_j$ is the set of $N_j$ decision points of bearing $j$. $\mathcal L$ is maximised with L-BFGS-B from two starting points. Development uses leave-one-bearing-out validation on the 15 XJTU-SY bearings. For PRONOSTIA, the model refitted on all 15 bearings is frozen, and one scale parameter is refitted on the 6 learning bearings.

### 4.13 Evaluation quantities

For a bearing with $N$ decision points, failure time $E$ and remaining lives $L_t$:

**Brier score** of the event "failure within $h$ minutes" ($h = 10, 30, 60, 120$):

$$
\mathrm{BS}(h) = \frac{1}{N} \sum_{t} \Big( p_t(h) - \mathbf 1\{ L_t \le h \} \Big)^2 .
$$

**Coverage** of the affordable wait (target $\rho$):

$$
\mathrm{Cov} = \frac{1}{N} \sum_{t} \mathbf 1\{ L_t < \bar h_t \}.
$$

**Replacement policy** with preparation time $D \in \{5, 10, 20, 30\}$ min: replacement is ordered the first time the wait falls to $D$ or below, and performed $D$ minutes later,

$$
t_R = \min\{ t : \bar h_t \le D \} + D .
$$

The bearing fails before replacement if $E < t_R$; otherwise the unused life is $E - t_R$.

**Long-run cost per operating hour** (renewal–reward theorem), with one cycle per bearing, cost $c_j = C_P$ for a timely replacement and $c_j = C_F$ for a failure, and operating time $\tau_j = \min\{ t_{R,j}, E_j \}$:

$$
g = \frac{\sum_j c_j}{\sum_j \tau_j}.
$$

The **break-even ratio** is the value of $C_F/C_P$ above which the fuzzy policy costs less than a given baseline.

**Paired bootstrap.** Differences between two models are resampled over bearings (10,000 resamples; stratified by rig for the pooled test), and a difference is called significant when its 95% interval excludes 0.

---

## 5. Notation

| Symbol | Meaning |
|---|---|
| $t$ | decision time (one per minute) |
| $r_t$ | degradation ratio (RMS over healthy level, larger of two channels) |
| $\tilde A_t,\ T_t,\ P_t$ | abnormality, trend (h⁻¹), persistence |
| $\mu_k$ | membership of label $k \in \{0,1,2\}$ |
| $w_r(t)$ | firing strength of rule $r$ (27 rules) |
| $a_r,\ b_r$ | transient and persistent hazard of rule $r$ |
| $\tau$ | transient time constant |
| $\alpha,\ \delta$ | coefficients of $\ln a_r$ and $\ln b_r$ |
| $f(n,F),\ \gamma$ | load–speed factor and its load exponent |
| $a_t,\ b_t$ | blended transient and persistent hazard |
| $\lambda_t(s),\ H_t(h)$ | blended hazard and cumulative hazard |
| $p_t(h)$ | probability of failure within a wait $h$ |
| $\rho,\ c$ | risk limit and $c = -\ln(1-\rho)$ |
| $\bar h_t$ | maximum affordable wait |
| $W_0$ | principal branch of the Lambert $W$ function |
| $D$ | preparation time of the replacement policy |
| $L_t,\ E$ | remaining life at $t$, failure time |

## 6. Citation

If you use this code, please cite:

```bibtex
@inproceedings{Chalkhane2027,
  author    = {Chalkhane, Loubna and Hamlich, Mohamed and Ventura Soto, Sebasti{\'a}n},
  title     = {How long can we afford to wait? Risk-calibrated bearing replacement from fuzzy hazard rules},
  booktitle = {SADASC 2027},
  publisher = {Springer},
  series    = {Communications in Computer and Information Science},
  year      = {2027},
  note      = {Under review}
}
```
