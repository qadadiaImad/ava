# Grid reduction for AVA under the 10% variance-ratio test

Exact search algorithm for linear-interpolation passages (repo curve and ATM expiry × tenor volatility surface).

*26 November 2026*

## 1. Problem

A valuation exposure with $N$ risk parameters is reduced to $m < N$ parameters before computing AVAs. The reduction is acceptable if the variance of the P&L difference between the full and the reduced exposure, measured on the last $D = 100$ trading days, is at most 10% of the variance of the full P&L (prudent valuation RTS, Delegated Regulation (EU) 2016/101; article and threshold wording to be confirmed against the text).

**Goal.** Find the grid with the fewest pillars whose ratio stays below a chosen threshold $\tau \le 10\\%$.

## 2. Notation

- $X \in \mathbb{R}^{D \times N}$: historical shocks, one row $x_t$ per day; $v \in \mathbb{R}^N$: sensitivities.
- $S$: set of kept pillars, $|S| = m$. $R_S \in \mathbb{R}^{m \times N}$: restriction to $S$.
- $P_S \in \mathbb{R}^{N \times m}$: passage matrix. Rows sum to 1. A kept pillar has weight 1 on itself. A removed pillar $i$ with nearest kept neighbours $a < i < b$ has

  $$\lambda_i = \frac{u_b - u_i}{u_b - u_a} \text{ on } a, \qquad 1 - \lambda_i \text{ on } b,$$

  where $u$ is the interpolation coordinate (e.g. $T$, $\sqrt{T}$ or $\log T$; use the one of the risk system).
- $\Pi_S = P_S R_S$ (a projector, since $R_S P_S = I_m$).

The same matrix does two things: it aggregates sensitivities, $v_{\mathrm{red}} = P_S^\top v$, and it interpolates shocks, $\hat{x}_t = \Pi_S x_t$. Hence

$$\mathrm{TE}_t(S) = v^\top (x_t - \Pi_S x_t) = w_S^\top x_t, \qquad w_S = (I - \Pi_S)^\top v, \qquad \rho(S) = \frac{\mathrm{Var}_t\big(\mathrm{TE}_t(S)\big)}{\mathrm{Var}_t\big(v^\top x_t\big)}. \tag{1}$$

The ratio is computed directly on the $D$-day series. The covariance matrix is never built (with $D = 100$ it would have rank at most 99 anyway).

## 3. Three properties that drive the algorithm

1. **Order does not matter.** With linear interpolation in a fixed coordinate, removing pillars one by one in any order gives the same $P_S$. A scenario is a *set* $S$, so there are $2^N$ scenarios, not $N!$.
2. **Variance is not additive.** If pillar $i$ is removed from the current grid (neighbours $a, b$, accumulated sensitivity $\hat{w}_i$, residual $r_{i,t} = x_{i,t} - \lambda_i x_{a,t} - (1 - \lambda_i) x_{b,t}$):

   $$\mathrm{Var}(\mathrm{TE}_{\mathrm{new}}) = \mathrm{Var}(\mathrm{TE}_{\mathrm{old}}) + \hat{w}_i^2\, \mathrm{Var}(r_i) + 2\, \hat{w}_i\, \mathrm{Cov}(\mathrm{TE}_{\mathrm{old}}, r_i).$$

   The last term depends on the whole grid and can be negative.
3. **Consequence.** $\rho$ is not monotone in $S$, optimal grids of different sizes are not nested, and a greedy removal is only a heuristic. Only enumeration guarantees the optimum.

## 4. Gap formulation (exact, no approximation)

A *gap* $(a, b)$ is a pair of consecutive kept pillars; all pillars strictly between them are removed. Its error series depends only on $a$ and $b$:

$$g_t(a, b) = \sum_{a < i < b} v_i \big( x_{i,t} - \lambda_i x_{a,t} - (1 - \lambda_i) x_{b,t} \big), \qquad t = 1, \dots, D. \tag{2}$$

For a grid $S = \lbrace s_1 < \dots < s_m \rbrace$,

$$\mathrm{TE}_t(S) = \sum_{k=1}^{m-1} g_t(s_k, s_{k+1}). \tag{3}$$

There are only $n(n-1)/2$ gaps on an axis of $n$ pillars. They are computed once; every grid is then a sum of at most $n - 1$ stored series.

**Incremental update** (used with a Gray-code enumeration, where consecutive grids differ by one pillar). Removing $j$ with kept neighbours $a, b$:

$$\mathrm{TE} \leftarrow \mathrm{TE} - g(a, j) - g(j, b) + g(a, b),$$

and the reverse for reinserting $j$. Cost: three vector operations of length $D$.

**Pivot (dual) view.** The reduced sensitivities are $v_{\mathrm{red}} = P_S^\top v$ and $\mathrm{TE}_t = v^\top x_t - v_{\mathrm{red}}^\top x_{S,t}$. It gives the same number. It is used for the final output (the AVA is computed on $v_{\mathrm{red}}$) and as an independent check.

## 5. Algorithm A: one axis (repo curve)

**Algorithm 1 — Exact 1D search**

**Require:** $X \in \mathbb{R}^{D \times n}$, $v \in \mathbb{R}^n$, coordinates $u$, threshold $\tau$

1. $\sigma^2 \leftarrow \mathrm{Var}_t(Xv)$
2. **for all** pairs $a < b$: compute $g(a, b)$ by (2)
3. **for all** $S \subseteq \lbrace 1, \dots, n \rbrace$ with $1, n \in S$ ($2^{n-2}$ grids):
   - $\mathrm{TE} \leftarrow \sum_k g(s_k, s_{k+1})$; $\rho(S) \leftarrow \mathrm{Var}_t(\mathrm{TE}) / \sigma^2$
   - $\mathrm{best}[|S|] \leftarrow$ the grid with the smallest $\rho$ among grids of size $|S|$
4. **return** $\mathrm{best}[m^\star]$, where $m^\star = \min \lbrace m : \rho(\mathrm{best}[m]) \le \tau \rbrace$

In numpy the loop is one batched product $A\,G$, with $A$ the (grids × gaps) indicator matrix and $G$ the (gaps × $D$) matrix of gap series, processed in chunks. For $n = 20$: 190 gaps, $2^{18} \approx 262\,000$ grids, a few seconds.

## 6. Algorithm B: two axes (ATM surface, expiry × tenor)

Shocks on day $t$ form a matrix $X_t \in \mathbb{R}^{n_E \times n_K}$, sensitivities a matrix $V$. Reduction is tensor: grids $S_E$, $S_K$, passage $P_{S_E} \otimes P_{S_K}$, interpolated surface $\hat{X}_t = \Pi_E X_t \Pi_K^\top$, reduced sensitivities $V_{\mathrm{red}} = P_{S_E}^\top V P_{S_K}$.

**Conditional 1D problem.** With $S_K$ fixed, let $Y_t = X_t \Pi_K^\top$ (surface interpolated in tenor only). Then

$$\mathrm{TE}_t = \underbrace{\langle V, X_t - Y_t \rangle}_{c_t \text{ (fixed)}} + \sum_{\text{expiry gaps } (a,b)} \underbrace{\sum_{a < i < b} \sum_k V_{ik} \big( Y_{t,ik} - \lambda_i Y_{t,ak} - (1 - \lambda_i) Y_{t,bk} \big)}_{g_t^E(a,b)}. \tag{4}$$

This is Algorithm A on the expiry axis with a constant offset series $c$. The tenor search with $S_E$ fixed is symmetric ($Y_t = \Pi_E X_t$).

**Algorithm 2 — Alternating exact search for a size target $(m_E, m_K)$**

**Require:** $X_t$, $V$, start grid $S_K$ (e.g. full grid), sizes $m_E$, $m_K$

1. **repeat**
   1. build $c$ and the expiry gaps $g^E$ from (4) with $S_K$ fixed
   2. $S_E \leftarrow \arg\min \lbrace \rho(S) : |S| = m_E \rbrace$ by exhaustive 1D search ($2^{n_E - 2}$ grids)
   3. build $c$ and the tenor gaps $g^K$ with $S_E$ fixed
   4. $S_K \leftarrow \arg\min \lbrace \rho(S) : |S| = m_K \rbrace$ by exhaustive 1D search ($2^{n_K - 2}$ grids)
2. **until** $(S_E, S_K)$ unchanged
3. **return** $(S_E, S_K, \rho)$

Each step is an exact conditional optimum and never increases $\rho$, so the loop terminates. The result is a local optimum, not a guaranteed global one. Mitigations: several start grids (full grid, greedy grid, both axis orders) and a final swap test (reinsert one pillar, remove another, keep if $\rho$ decreases).

**Outer loop.** Visit size pairs by increasing $m_E m_K$ and stop at the first pair with $\rho \le \tau$, after checking all pairs with the same product.

**Global benchmark (optional, run once).** For each of the $2^{n_E - 2}$ expiry grids, build the tenor gaps and walk all tenor grids in Gray-code order with the incremental update. This is the true optimum; it needs compiled code (numba or C). Rebuild the TE series from scratch every few thousand steps to limit rounding drift.

## 7. Cost for an 18 × 20 surface

Order-of-magnitude estimates, not measured timings.

| Search | Grids | Operations | Indicative time |
|---|---|---|---|
| Expiry pass ($S_K$ fixed) | $2^{16} \approx 6.6 \times 10^4$ | $\sim 10^9$ | < 1 s (numpy) |
| Tenor pass ($S_E$ fixed) | $2^{18} \approx 2.6 \times 10^5$ | $\sim 5 \times 10^9$ | 1–3 s (numpy) |
| Alternating, one size pair, 4 starts | – | $\sim 10^{11}$ | about 1 min |
| Global, gaps + Gray code | $2^{34} \approx 1.7 \times 10^{10}$ | $\sim 10^{13}$ | hours on one core, compiled |
| Global, naive | $2^{34}$ | $\sim 6 \times 10^{14}$ | about a day |

## 8. Controls

1. **Formula check.** On random grids, compare the gap result with the direct formula (1) and with the pivot formula. On a synthetic 6 × 7 test the three agree to machine precision ($10^{-16}$).
2. **Optimality check.** Compare the alternating result with the global benchmark at least once on the real portfolio. On the same synthetic test, alternating with 4 starts reached the global optimum for all 20 size pairs; this is an indication, not a guarantee.
3. **Margin.** Target $\tau$ of 5–7% rather than 10%: the 100-day window rolls and $v$ changes.
4. **Stability.** Re-run $\rho$ for the retained grid on several dates and portfolios before freezing it; review on a fixed schedule.
5. **Consistency.** Same interpolation coordinate and same shock definition (absolute or relative) as the risk system, otherwise the measured TE is not the one actually incurred.
6. **Ends.** Keep the first and last pillar of each axis (no extrapolation); otherwise define flat extrapolation and add the corresponding one-sided gaps.
