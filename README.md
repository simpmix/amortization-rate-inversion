# Closed-Form Amortization Rate & Continuous Bernoulli-Planck Inversion

A cancellation-free, pole-free closed-form solver for the periodic interest rate $r \ge 0$ in the fixed-payment amortization equation:

$$\frac{M}{P} = \frac{r}{1 - (1+r)^{-n}} \qquad (n \ge 1,\; nM \ge P)$$

and its continuous limit ($n \to \infty$, $u = nr$):

$$\frac{u}{1 - e^{-u}} = k \quad \Longleftrightarrow \quad u = k + W_0(-k e^{-k}).$$

## Contents

- [`loan_rate.py`](loan_rate.py) — Reference Python implementation (`loan_rate_arith`, `loan_rate`, `certified_bracket`, `continuous_bernoulli_inv`), machine-checked symbolic proofs over $\mathbb{Q}(n)$ via `RatFunc`, and 60/80-digit `Decimal` verification suite.
- [`loan_rate_paper.tex`](loan_rate_paper.tex) — LaTeX manuscript containing full derivations, Theorem 1 ($-\frac{1}{108} \le \kappa(n) < \frac{1}{270}$ for all real $n \ge 3$), Theorem 2 (uniform small-rate remainder bound $|r - r_0|/r < 1.52 \times 10^{-13}$ for $0 < n\ln(1+r_0) < 3 \times 10^{-4}$), floating-point guards, and benchmarks.
- [`loan_rate_paper.pdf`](loan_rate_paper.pdf) — Compiled PDF version of the manuscript.

## Quick Start

Run the verification suite and worked mortgage example (requires Python 3.8+, standard library only):

```bash
python loan_rate.py
```

Compile the LaTeX paper (standard TeX Live / MiKTeX):

```bash
pdflatex loan_rate_paper.tex
pdflatex loan_rate_paper.tex
```

## Implemented Methods (`loan_rate(P, M, n, method=...)`)

| Method | Cost | Notes / Observed Max Rel. Error (1,425-pt sweep) |
| :--- | :--- | :--- |
| `arith` | `+ - * /` (excl. overflow guard) | Pure rational $r_0$; proven $< 1.52 \times 10^{-13}$ for $x < 3 \times 10^{-4}$; `1.37e-2` observed sweep max |
| `newton` | 1 `log1p`, 1 `exp` | `3.20e-5` observed sweep max |
| `halley` | 1 `log1p`, 1 `exp` | `4.59e-7` observed sweep max |
| `householder` (default) | 1 `log1p`, 1 `exp` | 4th-order Householder step; `6.74e-9` observed sweep max |
| `exact` | 2 `log1p`, 2 `exp` | Householder-4 + Newton; `1.30e-12` observed sweep max |

*Note: Sweeps measure observed errors across $n \in [3, 10^5]$, $t \in [10^{-5}, 10^{250}]$; analytical global guarantees are proven in the paper for $n=1,2$ and the $n \ge 3, x < 3\times 10^{-4}$ regime, and `certified_bracket(P, M, n)` provides a 50-digit `Decimal` outward-rounded enclosure for any input.*
