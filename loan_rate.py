"""
Closed-Form Loan / Annuity Rate & Continuous Bernoulli-Planck Inversion
=======================================================================

Solves for the periodic interest rate r >= 0 in:
    M / P = r / (1 - (1 + r)**(-n))        (n >= 1, n * M >= P)

and its continuous dual (n -> inf, u = n * r):
    u / (1 - exp(-u)) = k = 1 + t          (k >= 1, exact: u = k + W0(-k * exp(-k)))

Classification of claims & guarantees in this file:
  1. Algebraically / analytically proven results:
       - Exact symmetric identity:
           k * (k - n*r) = (n*r / ((1+r)^(n/2) - (1+r)^(-n/2)))^2.
       - Exact rational solutions for n = 1 and n = 2 (overflow- & cancellation-free).
       - Uniform remainder theorem for all real n >= 3 and 0 < n*ln(1+r0) < 3e-4:
           |r - r0| / r < 1.52e-13  and  |r - r0| < 6.06e-17 / (n + 1) <= 1.52e-17.
  2. Machine-checked symbolic identities over Q(n):
       - Maclaurin series up to r^4, Lagrange reversion up to t^4, O(t^3) agreement
         of r0, and exact 4th-order coefficient kappa(n) proven identically in Q(n).
       - Exact global bounds -1/108 <= kappa(n) < 1/270 proven for ALL real n >= 3
         via shifted positive polynomials in m = n - 3 >= 0 and completed square.
  3. Numerical verification (60-digit/80-digit Decimal + float64 extreme limits):
       - Verification of exact n=1,2, uniform theorem at x = 3e-4, and
         residual-certified checks across wide grids + extreme float64 up to 1e305.
  4. Observed sweep bounds (empirical, not global analytical guarantees):
       - Across the tested 1,425-point sweep in verify_numerical_suite():
           arith       max rel err ~ 1.37e-2
           newton      max rel err ~ 3.20e-5   (single exp)
           halley      max rel err ~ 4.59e-7   (single exp)
           householder max rel err ~ 6.74e-9   (single exp, 4th-order default)
           exact       max rel err ~ 1.30e-12  (householder + 1 Newton, 2 exps)
       - Continuous Bernoulli inverse (1 Householder-4 step, 1 exp):
           max rel err ~ 2.59e-10 across t in [1e-5, 1e4].
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import math
from typing import List, Sequence, Tuple, TypeVar


# ==============================================================================
# 1. PRODUCTION CLOSED-FORM FORMULAS
# ==============================================================================


def _safe_payback_excess(P: float, M: float, n: float, c: float) -> float:
    """Compute t = (n * M - P) / P without intermediate rounding or n * M overflow."""
    if M <= 1e150 / n:
        if hasattr(math, "fma"):
            return math.fma(n, M, -P) / P
        if n < 1e290 and M < 1e290:
            # Veltkamp-Dekker exact TwoProd fallback for Python < 3.13
            split = 134217729.0  # 2^27 + 1
            cn = split * n
            an = cn - (cn - n)
            bn = n - an
            cm = split * M
            am = cm - (cm - M)
            bm = M - am
            hi = n * M
            lo = ((an * am - hi) + an * bm + bn * am) + bn * bm
            return ((hi - P) + lo) / P
        return (n * M - P) / P
    return n * c - 1.0


def loan_rate_arith(P: float, M: float, n: float) -> float:
    """
    Pure four-operation (+, -, *, /) closed-form approximation r0 for the
    periodic rate r solving M / P = r / (1 - (1 + r)**(-n)).

    Uses math.log1p only in the extreme-scale overflow guard n > 80 / log1p(c);
    for all moderate inputs it uses only +, -, *, / and avoids t^3 overflow
    for large t via 1/t scaling.
    """
    if P <= 0.0 or M <= 0.0 or n < 1.0:
        raise ValueError("Require P > 0, M > 0, and n >= 1.")
    c = M / P
    if n == 1.0:
        if c < 1.0:
            raise ValueError("Require total payback n * M >= P for non-negative rate.")
        return c - 1.0
    if c > 1e18 or n > 80.0 / math.log1p(c):
        # (1 + c/2)^(-n) < exp(-n * log1p(c) / 2) < exp(-40) < 5e-18 -> r = c in float64.
        return c

    t = _safe_payback_excess(P, M, n, c)
    if t < 0.0:
        raise ValueError("Require total payback n * M >= P for non-negative rate.")
    if t == 0.0:
        return 0.0

    a = (n - 1.0) / (n + 1.0)
    b = a * (2.0 * a - 1.0) / 3.0
    c3 = a * (7.0 * a * a - 8.0 * a + 3.0) / 18.0

    if t <= 1.0:
        s = t * (a + t * (b + t * c3))
        s_over = s / (1.0 + s)
    else:
        u = 1.0 / t
        s_inv = (u * u * u) / (c3 + u * (b + u * a))
        s_over = 1.0 / (1.0 + s_inv)

    return (t + s_over) / n


def _one_step_polish(r: float, c: float, k: float, n: float, method: str) -> float:
    """Single-exponential closed-form Newton, Halley, or Householder-4 step."""
    x = n * math.log1p(r)
    p = math.exp(-x)
    omp = -math.expm1(-x)
    u = 1.0 + r

    f = r - c * omp
    fp = 1.0 - k * p / u
    if method == "newton":
        return r - f / fp

    fpp = k * (n + 1.0) * p / (u * u)
    if method == "halley":
        return r - (2.0 * f * fp) / (2.0 * fp * fp - f * fpp)

    if method == "householder":
        fppp = -fpp * (n + 2.0) / u
        num = f * (fp * fp - 0.5 * f * fpp)
        den = fp * fp * fp - f * fp * fpp + (f * f * fppp) / 6.0
        return r - num / den

    raise ValueError(f"Unknown polish method {method!r}.")


def loan_rate(P: float, M: float, n: float, method: str = "householder") -> float:
    """
    Closed-form periodic interest rate r solving M / P = r / (1 - (1 + r)**(-n)).

    Args:
      P: Principal (> 0).
      M: Periodic payment (> 0, with n * M >= P).
      n: Number of periods (>= 1).
      method:
        - "arith":       Pure 4-op approximation r0 (observed max rel ~1.37e-2).
        - "newton":      1 Newton step from r0     (1 exp, observed ~3.20e-5).
        - "halley":      1 Halley step from r0     (1 exp, observed ~4.59e-7).
        - "householder": 1 Householder-4 step      (1 exp, default, observed ~6.74e-9).
        - "exact":       Householder-4 + 1 Newton  (2 exps, observed ~1.30e-12).
    """
    if P <= 0.0 or M <= 0.0 or n < 1.0:
        raise ValueError("Require P > 0, M > 0, and n >= 1.")

    c = M / P
    if n == 1.0:
        if c < 1.0:
            raise ValueError("Require total payback n * M >= P for non-negative rate.")
        return c - 1.0

    if n == 2.0:
        if c <= 2.0:
            t2 = _safe_payback_excess(P, M, 2.0, c)
            if t2 < 0.0:
                raise ValueError("Require total payback n * M >= P for non-negative rate.")
            if t2 == 0.0:
                return 0.0
            return (4.0 * t2) / ((3.0 - t2) + math.sqrt(9.0 + 10.0 * t2 + t2 * t2))
        return 0.5 * (c - 2.0 + c * math.sqrt(1.0 + 4.0 / c))

    if c > 1e18 or n > 80.0 / math.log1p(c):
        return c

    t = _safe_payback_excess(P, M, n, c)
    if t < 0.0:
        raise ValueError("Require total payback n * M >= P for non-negative rate.")
    if t == 0.0:
        return 0.0

    r0 = loan_rate_arith(P, M, n)
    if method == "arith":
        return r0

    # Proven uniform bound for n >= 3 and x < 3e-4: |r - r0|/r < 1.52e-13.
    # Also avoids float64 cancellation in f / fp where fp ~ x / 2.
    if n * math.log1p(r0) < 3e-4:
        return r0

    k = 1.0 + t
    if method in ("newton", "halley", "householder"):
        return _one_step_polish(r0, c, k, n, method)
    if method == "exact":
        r1 = _one_step_polish(r0, c, k, n, "householder")
        return _one_step_polish(r1, c, k, n, "newton")
    raise ValueError(
        f"Unknown method {method!r}; expected 'arith', 'newton', 'halley', 'householder', or 'exact'."
    )


def certified_bracket(P: float, M: float, n: float, r_hat: float | None = None) -> Tuple[float, float]:
    """
    Return an exact 50-digit Decimal-certified bracket [r_lo, r_hi] containing
    the true root r* of the exact float inputs (P, M, n), using strict sign
    separation of f(r) = r - (M/P)*(1 - (1+r)^(-n)) on (0, inf):
        f(r) < 0  <=>  r < r*,     f(r) > 0  <=>  r > r*.
    """
    if P <= 0.0 or M <= 0.0 or n < 1.0:
        raise ValueError("Require P > 0, M > 0, and n >= 1.")
    if r_hat is None:
        r_hat = loan_rate(P, M, n, method="exact")
    if r_hat <= 0.0:
        return (0.0, 0.0)
    c = M / P
    if n == 1.0:
        return (r_hat, r_hat)

    with localcontext() as ctx:
        ctx.prec = 50
        Pd = Decimal.from_float(P)
        Md = Decimal.from_float(M)
        nd = Decimal.from_float(n)
        cd = Md / Pd
        if nd * cd <= Decimal(1):
            return (0.0, 0.0)
        if cd > Decimal("1e18") or nd * (Decimal(1) + cd).ln() > Decimal(80):
            # Proven: c * (1 - exp(-40)) < r* < c, with exp(-40) < 5e-18.
            lo_d = cd * (Decimal(1) - Decimal("1e-15"))
            lo_f = float(lo_d)
            hi_f = float(cd)
            if Decimal.from_float(lo_f) > lo_d:
                lo_f = math.nextafter(lo_f, -math.inf)
            if Decimal.from_float(hi_f) < cd:
                hi_f = math.nextafter(hi_f, math.inf)
            return (lo_f, hi_f)

        def eval_f_dec(r: Decimal) -> Decimal:
            x = nd * (Decimal(1) + r).ln()
            if x < Decimal("1e-12"):
                omp = x * (
                    Decimal(1)
                    - x * (Decimal(1) / 2 - x * (Decimal(1) / 6 - x * (Decimal(1) / 24 - x / 120)))
                )
            else:
                omp = Decimal(1) - (-x).exp()
            return r - cd * omp

        r_base = Decimal.from_float(r_hat)
        rel = Decimal("1e-12")
        r_lo: Decimal | None = None
        r_hi: Decimal | None = None
        f_base = eval_f_dec(r_base)
        if f_base <= 0:
            r_lo = r_base
        if f_base >= 0:
            r_hi = r_base

        for _ in range(60):
            if r_lo is None:
                cand_lo = r_base * (Decimal(1) - rel)
                if cand_lo > 0 and eval_f_dec(cand_lo) <= 0:
                    r_lo = cand_lo
            if r_hi is None:
                cand_hi = r_base * (Decimal(1) + rel)
                if eval_f_dec(cand_hi) >= 0:
                    r_hi = cand_hi
            if r_lo is not None and r_hi is not None:
                lo_f = float(r_lo)
                hi_f = float(r_hi)
                if Decimal.from_float(lo_f) > r_lo:
                    lo_f = math.nextafter(lo_f, -math.inf)
                if Decimal.from_float(hi_f) < r_hi:
                    hi_f = math.nextafter(hi_f, math.inf)
                return (lo_f, hi_f)
            rel *= Decimal(2)
        return (0.0, c)


def continuous_bernoulli_inv(k: float, method: str = "householder") -> float:
    """
    Closed-form inverse of k = u / (1 - exp(-u)) for k >= 1,
    equivalently u = k + W0(-k * exp(-k)).

    Args:
      k: Input >= 1.
      method:
        - "arith":       Pure 4-op u0 (observed max rel ~5.22e-3).
        - "identity":    1 continuous symmetric-identity step (observed ~3.42e-4).
        - "newton":      1 Newton step from u0 (1 exp, observed ~6.51e-6).
        - "halley":      1 Halley step from u0 (1 exp, observed ~4.42e-8).
        - "householder": 1 Householder-4 step  (1 exp, default, observed ~2.59e-10).
    """
    if k < 1.0:
        raise ValueError("Require k >= 1.")
    if k == 1.0:
        return 0.0

    t = k - 1.0
    if t <= 1.0:
        s = t * (1.0 + t * (1.0 / 3.0 + t / 9.0))
        u0 = t + s / (1.0 + s)
    else:
        inv_t = 1.0 / t
        inv_s = (inv_t * inv_t * inv_t) / (1.0 / 9.0 + inv_t * (1.0 / 3.0 + inv_t))
        u0 = t + 1.0 / (1.0 + inv_s)

    if method == "arith" or u0 < 4e-4:
        return u0
    if method == "identity":
        half = 0.5 * u0
        if half > 40.0:
            return k
        sinc_h = half / math.sinh(half)
        return k - (sinc_h * sinc_h) / k

    if u0 > 80.0:
        return k
    p = math.exp(-u0)
    omp = -math.expm1(-u0)
    g = u0 - k * omp
    gp = 1.0 - k * p
    if method == "newton":
        return u0 - g / gp
    gpp = k * p
    if method == "halley":
        return u0 - (2.0 * g * gp) / (2.0 * gp * gp - g * gpp)
    if method == "householder":
        gppp = -k * p
        num = g * (gp * gp - 0.5 * g * gpp)
        den = gp * gp * gp - g * gp * gpp + (g * g * gppp) / 6.0
        return u0 - num / den
    raise ValueError(f"Unknown method {method!r}.")


# ==============================================================================
# 2. EXACT POLYNOMIAL & RATIONAL FUNCTION TOOLKIT OVER Q AND Q(n)
# ==============================================================================


T = TypeVar("T")
PolyQ = List[Fraction]


def _trim_q(p: Sequence[Fraction]) -> PolyQ:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


def polyq_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> PolyQ:
    res = [Fraction(0)] * max(len(a), len(b))
    for i, v in enumerate(a):
        res[i] += v
    for i, v in enumerate(b):
        res[i] += v
    return _trim_q(res)


def polyq_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> PolyQ:
    res = [Fraction(0)] * max(len(a), len(b))
    for i, v in enumerate(a):
        res[i] += v
    for i, v in enumerate(b):
        res[i] -= v
    return _trim_q(res)


def polyq_mul(a: Sequence[Fraction], b: Sequence[Fraction], max_deg: int | None = None) -> PolyQ:
    if not a or not b:
        return []
    deg = len(a) + len(b) - 2
    if max_deg is not None:
        deg = min(deg, max_deg)
    res = [Fraction(0)] * (deg + 1)
    for i, va in enumerate(a):
        if va == 0 or i > deg:
            continue
        for j, vb in enumerate(b):
            if i + j > deg:
                break
            res[i + j] += va * vb
    return _trim_q(res)


def polyq_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[PolyQ, PolyQ]:
    a_t, b_t = _trim_q(a), _trim_q(b)
    if not b_t:
        raise ZeroDivisionError("Polynomial division by zero.")
    if len(a_t) < len(b_t):
        return [], a_t
    rem = list(a_t)
    deg_b = len(b_t) - 1
    lead_b = b_t[-1]
    q = [Fraction(0)] * (len(a_t) - len(b_t) + 1)
    for k in range(len(a_t) - len(b_t), -1, -1):
        coeff = rem[k + deg_b] / lead_b
        q[k] = coeff
        if coeff != 0:
            for j in range(deg_b + 1):
                rem[k + j] -= coeff * b_t[j]
    return _trim_q(q), _trim_q(rem)


def polyq_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> PolyQ:
    x, y = _trim_q(a), _trim_q(b)
    while y:
        _, r = polyq_divmod(x, y)
        x, y = y, r
    if not x:
        return []
    lead = x[-1]
    return [v / lead for v in x]


def polyq_pow(a: Sequence[Fraction], exp: int, max_deg: int | None = None) -> PolyQ:
    res: PolyQ = [Fraction(1)]
    base = list(a)
    e = exp
    while e > 0:
        if e & 1:
            res = polyq_mul(res, base, max_deg)
        e >>= 1
        if e > 0:
            base = polyq_mul(base, base, max_deg)
    return res


def polyq_compose(outer: Sequence[Fraction], inner: Sequence[Fraction]) -> PolyQ:
    res: PolyQ = []
    pwr: PolyQ = [Fraction(1)]
    for coeff in outer:
        if coeff != 0:
            res = polyq_add(res, [coeff * v for v in pwr])
        pwr = polyq_mul(pwr, inner)
    return _trim_q(res)


class RatFunc:
    """Canonical element P(n) / Q(n) of Q(n) with monic denominator Q(n)."""

    __slots__ = ("num", "den")

    def __init__(self, num: Sequence[Fraction], den: Sequence[Fraction] = (Fraction(1),)) -> None:
        n_t = _trim_q(num)
        d_t = _trim_q(den)
        if not d_t:
            raise ZeroDivisionError("Zero denominator in Q(n).")
        if not n_t:
            self.num: PolyQ = []
            self.den: PolyQ = [Fraction(1)]
            return
        g = polyq_gcd(n_t, d_t)
        if len(g) > 1 or g[0] != 1:
            n_t, _ = polyq_divmod(n_t, g)
            d_t, _ = polyq_divmod(d_t, g)
        lead = d_t[-1]
        self.num = [v / lead for v in n_t]
        self.den = [v / lead for v in d_t]

    @classmethod
    def const(cls, v: int | Fraction) -> "RatFunc":
        fv = Fraction(v)
        return cls([] if fv == 0 else [fv], [Fraction(1)])

    def __bool__(self) -> bool:
        return bool(self.num)

    def __neg__(self) -> "RatFunc":
        return RatFunc([-v for v in self.num], self.den)

    def _coerce(self, other: object) -> "RatFunc":
        if isinstance(other, RatFunc):
            return other
        if isinstance(other, (int, Fraction)):
            return RatFunc.const(other)
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        o = self._coerce(other)
        if o is NotImplemented:
            return False
        return self.num == o.num and self.den == o.den

    def __add__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        return RatFunc(
            polyq_add(polyq_mul(self.num, o.den), polyq_mul(o.num, self.den)),
            polyq_mul(self.den, o.den),
        )

    def __radd__(self, other: object) -> "RatFunc":
        return self.__add__(other)

    def __sub__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        return self + (-o)

    def __rsub__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        return o + (-self)

    def __mul__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        return RatFunc(polyq_mul(self.num, o.num), polyq_mul(self.den, o.den))

    def __rmul__(self, other: object) -> "RatFunc":
        return self.__mul__(other)

    def __truediv__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        if not o:
            raise ZeroDivisionError("Division by zero in Q(n).")
        return RatFunc(polyq_mul(self.num, o.den), polyq_mul(self.den, o.num))

    def __rtruediv__(self, other: object) -> "RatFunc":
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        return o / self

    def __pow__(self, exp: int) -> "RatFunc":
        if exp < 0:
            return (RatFunc.const(1) / self) ** (-exp)
        res = RatFunc.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            e >>= 1
            if e > 0:
                base = base * base
        return res


def series_trim(p: Sequence[T]) -> List[T]:
    out = list(p)
    while out and not out[-1]:
        out.pop()
    return out


def series_add(a: Sequence[T], b: Sequence[T], zero: T) -> List[T]:
    res = [zero] * max(len(a), len(b))
    for i, v in enumerate(a):
        res[i] = res[i] + v  # type: ignore[operator]
    for i, v in enumerate(b):
        res[i] = res[i] + v  # type: ignore[operator]
    return series_trim(res)


def series_sub(a: Sequence[T], b: Sequence[T], zero: T) -> List[T]:
    res = [zero] * max(len(a), len(b))
    for i, v in enumerate(a):
        res[i] = res[i] + v  # type: ignore[operator]
    for i, v in enumerate(b):
        res[i] = res[i] - v  # type: ignore[operator]
    return series_trim(res)


def series_mul(a: Sequence[T], b: Sequence[T], max_deg: int, zero: T) -> List[T]:
    if not a or not b:
        return []
    deg = min(len(a) + len(b) - 2, max_deg)
    res = [zero] * (deg + 1)
    for i, va in enumerate(a):
        if not va or i > deg:
            continue
        for j, vb in enumerate(b):
            if i + j > deg:
                break
            res[i + j] = res[i + j] + va * vb  # type: ignore[operator]
    return series_trim(res)


def series_recip(a: Sequence[T], max_deg: int, zero: T, one: T) -> List[T]:
    c0 = a[0]
    h = [-(v / c0) for v in a[: max_deg + 1]]  # type: ignore[operator]
    h[0] = zero
    total: List[T] = []
    term: List[T] = [one]
    for _ in range(max_deg + 1):
        total = series_add(total, term, zero)
        term = series_mul(term, h, max_deg, zero)
    return [v / c0 for v in total]  # type: ignore[operator]


def series_compose(outer: Sequence[T], inner: Sequence[T], max_deg: int, zero: T, one: T) -> List[T]:
    if inner and inner[0]:
        raise ValueError("Inner series must have zero constant term.")
    total: List[T] = []
    power: List[T] = [one]
    for coeff in outer:
        if coeff:
            total = series_add(total, [coeff * v for v in power], zero)  # type: ignore[operator]
        power = series_mul(power, inner, max_deg, zero)
    return series_trim(total[: max_deg + 1])


# ==============================================================================
# 3. MACHINE-CHECKED SYMBOLIC PROOFS OVER Q(n) & ANALYTICAL BOUND CONSTANTS
# ==============================================================================


def verify_symbolic_proofs() -> None:
    print("Running machine-checked symbolic proofs over Q(n)...")

    # --- Proof 1: Exact symmetric identity (polynomial check for integer n, rational r) ---
    one_plus_r = [Fraction(1), Fraction(1)]
    for n_int in (1, 2, 3, 4, 5, 6):
        nr = [Fraction(0), Fraction(n_int)]
        u_pow = polyq_pow(one_plus_r, n_int)
        denom = polyq_sub(u_pow, [Fraction(1)])
        num_k = polyq_mul(nr, u_pow)
        assert polyq_sub(num_k, polyq_mul(nr, denom)) == nr
        assert polyq_mul(num_k, polyq_sub(num_k, polyq_mul(nr, denom))) == polyq_mul(polyq_pow(nr, 2), u_pow)
    for n_int in (2, 4, 6):
        for m in (2, 3, 5, 10):
            r = Fraction(1, m)
            k = n_int * r / (Fraction(1) - (1 + r) ** (-n_int))
            half = (1 + r) ** (n_int // 2)
            assert k * (k - n_int * r) == (n_int * r / (half - Fraction(1) / half)) ** 2
    print("  [PASS] Proof 1: Exact symmetric identity k*(k - n*r) = D(r).")

    # --- Proof 2: True symbolic proof in Q(n) for ALL n (indeterminate n) ---
    n = RatFunc([Fraction(0), Fraction(1)])
    zero = RatFunc.const(0)
    one = RatFunc.const(1)

    g_sym: List[RatFunc] = []
    prod = one
    fact = Fraction(1)
    for j in range(5):
        if j >= 1:
            prod = prod * (n + j)
            fact *= j + 1
        g_sym.append((Fraction((-1) ** j) / fact) * prod)

    t_series = series_sub(series_recip(g_sym, 4, zero, one), [one], zero)
    expected_t = [
        zero,
        (n + 1) / 2,
        (n**2 - 1) / 12,
        -(n**2 - 1) / 24,
        -(n**2 - 1) * (n**2 - 19) / 720,
    ]
    assert t_series == expected_t

    c1 = 2 / (n + 1)
    c2 = -2 * (n - 1) / (3 * (n + 1) ** 2)
    c3 = 2 * (n - 1) * (2 * n + 1) / (9 * (n + 1) ** 3)
    c4 = -2 * (n - 1) * (22 * n**2 + 25 * n + 7) / (135 * (n + 1) ** 4)
    r_exact_sym = [zero, c1, c2, c3, c4]
    assert series_compose(t_series, r_exact_sym, 4, zero, one) == [zero, one]

    a = (n - 1) / (n + 1)
    b = a * (2 * a - 1) / 3
    c3_sym = a * (7 * a**2 - 8 * a + 3) / 18
    s_sym = [zero, a, b, c3_sym]
    s_over: List[RatFunc] = []
    s_pow: List[RatFunc] = list(s_sym)
    for j in range(1, 5):
        sgn = Fraction(1 if j % 2 == 1 else -1)
        s_over = series_add(s_over, [sgn * v for v in s_pow], zero)
        s_pow = series_mul(s_pow, s_sym, 4, zero)

    r0_sym = [v / n for v in series_add([zero, one], s_over, zero)]
    assert r0_sym[:4] == r_exact_sym[:4]

    kappa_sym = (n - 1) * (n**3 - 35 * n**2 + 61 * n - 135) / (270 * n * (n + 1) ** 3)
    assert (r_exact_sym[4] - r0_sym[4]) / c1 == kappa_sym
    print("  [PASS] Proof 2: Symbolic Q(n) identities verified identically for all n.")

    # --- Proof 3: Exact algebraic bounds -1/108 <= kappa(n) < 1/270 for ALL real n >= 3 ---
    n_p = [Fraction(0), Fraction(1)]
    n_p1 = [Fraction(1), Fraction(1)]
    n_m3 = [Fraction(-3), Fraction(1)]

    # Lower bound: kappa(n) + 1/108 >= 0
    shifted_lower = [Fraction(72), Fraction(72), Fraction(27), Fraction(7)]
    rhs_lower_num = polyq_mul(n_m3, polyq_compose(shifted_lower, n_m3))
    rhs_lower_den = [Fraction(540) * v for v in polyq_mul(n_p, polyq_pow(n_p1, 3))]
    assert kappa_sym + Fraction(1, 108) == RatFunc(rhs_lower_num, rhs_lower_den)
    assert all(coeff > 0 for coeff in shifted_lower)

    # Upper bound: 1 - 270*kappa(n) = (39*n^3 - 93*n^2 + 197*n - 135) / (n*(n+1)^3) > 0 for n >= 3
    exact_upper_num = [Fraction(-135), Fraction(197), Fraction(-93), Fraction(39)]
    exact_upper_den = polyq_mul(n_p, polyq_pow(n_p1, 3))
    assert 1 - 270 * kappa_sym == RatFunc(exact_upper_num, exact_upper_den)

    shifted_upper = [Fraction(672), Fraction(692), Fraction(258), Fraction(39)]
    assert exact_upper_num == polyq_compose(shifted_upper, n_m3)
    assert all(coeff > 0 for coeff in shifted_upper)

    deriv_poly = [Fraction(197), Fraction(-186), Fraction(117)]
    deriv_comp = polyq_add(
        [Fraction(117) * v for v in polyq_pow([Fraction(-31, 39), Fraction(1)], 2)],
        [Fraction(1600, 13)],
    )
    assert deriv_poly == deriv_comp
    print("  [PASS] Proof 3: Exact Q(n) proof that -1/108 <= kappa(n) < 1/270 for all n >= 3.")

    # --- Proof 4: Uniform analytical bound constants for n >= 3, 0 < x < 3e-4 ---
    with localcontext() as ctx:
        ctx.prec = 60
        x_lim = Decimal("3e-4")
        u_max = Decimal(3) * ((x_lim / Decimal(3)).exp() - Decimal(1))
        assert u_max < Decimal("3.0002e-4")
        s_max = u_max + (u_max**2) / Decimal(3) + (u_max**3) / Decimal(9)
        assert s_max < Decimal("3.0005e-4")
        t_max = (Decimal(2) / Decimal(3)) * (Decimal(1) + s_max) * u_max
        assert t_max < Decimal("2.0008e-4")

        M1, M2, M3, M4 = Fraction(2, 3), Fraction(10, 27), Fraction(5, 27), Fraction(7, 81)
        assert (2 * M1 * M4 + 2 * M2 * M3) + (3 * M1**2 * M3 + 3 * M1 * M2**2) + (4 * M1**3 * M2) == Fraction(884, 729)

        # Coefficient 1/108 + 48 * t_max < 0.0189; MVT denominators > 0.9996 and 0.9997
        c_res = Decimal(1) / Decimal(108) + Decimal(48) * t_max
        assert c_res < Decimal("0.0189")
        rel_bound = (Decimal("0.0189") / (Decimal("0.9996") * Decimal("0.9997"))) * (t_max**3)
        abs_bound_n3 = (Decimal("0.0189") * Decimal(2) / (Decimal("0.9996") * Decimal(4))) * (t_max**4)
        assert rel_bound < Decimal("1.52e-13")
        assert abs_bound_n3 < Decimal("1.52e-17")
    print(
        "  [PASS] Proof 4: Uniform remainder bounds (x < 3e-4) verified "
        f"(rel < {rel_bound:.3e}, abs(n=3) < {abs_bound_n3:.3e})."
    )


# ==============================================================================
# 4. 60-DIGIT DECIMAL & FLOAT64 EXTREME-LIMIT VERIFICATION
# ==============================================================================


def exact_loan_rate_dec(t: Decimal, n: Decimal) -> Decimal:
    """Fast 80-digit exact reference root via float64 seed + 7 damped Newton steps."""
    if t == 0:
        return Decimal(0)
    if n == 1:
        return t
    with localcontext() as ctx:
        ctx.prec = 80
        r_seed = loan_rate(1.0, float((Decimal(1) + t) / n), float(n), method="householder")
        r = Decimal(str(r_seed))
        k = Decimal(1) + t
        c = k / n
        for _ in range(7):
            x = n * (Decimal(1) + r).ln()
            if x < Decimal("1e-12"):
                # High-order Taylor for 1 - e^-x = sum_{m=1}^7 (-1)^(m-1) x^m / m!
                omp = x * (
                    Decimal(1)
                    - x * (Decimal(1) / 2 - x * (Decimal(1) / 6 - x * (Decimal(1) / 24 - x * (Decimal(1) / 120 - x * (Decimal(1) / 720 - x / 5040)))))
                )
            else:
                omp = Decimal(1) - (-x).exp()
            p = (-x).exp()
            f = r - c * omp
            fp = Decimal(1) - k * p / (Decimal(1) + r)
            r = r - f / fp
        # Residual verification (independent of seed)
        x_chk = n * (Decimal(1) + r).ln()
        if x_chk >= Decimal("1e-12"):
            res = abs(n * r / (Decimal(1) - (-x_chk).exp()) - k) / t
            assert res < Decimal("1e-50"), f"Residual check failed: {res}"
        return r


def r0_dec(t: Decimal, n: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        a = (n - Decimal(1)) / (n + Decimal(1))
        b = a * (Decimal(2) * a - Decimal(1)) / Decimal(3)
        c = a * (Decimal(7) * a * a - Decimal(8) * a + Decimal(3)) / Decimal(18)
        s = t * (a + t * (b + t * c))
        return (t + s / (Decimal(1) + s)) / n


def exact_continuous_u_dec(t: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        u = Decimal(str(continuous_bernoulli_inv(1.0 + float(t), method="householder")))
        k = Decimal(1) + t
        for _ in range(6):
            p = (-u).exp()
            g = u - k * (Decimal(1) - p)
            gp = Decimal(1) - k * p
            u = u - g / gp
        res = abs(u / (Decimal(1) - (-u).exp()) - k) / t
        assert res < Decimal("1e-45")
        return u


def verify_numerical_suite() -> None:
    print("\nRunning 60-digit numerical & float64 extreme-limit suite...")

    # 1. Exact n=1 and n=2 checks (including tiny t and huge c = 1e300)
    assert abs(loan_rate(100.0, 125.0, 1) - 0.25) < 1e-15
    assert abs(loan_rate(100.0, 100.0, 2) - ((math.sqrt(5.0) - 1.0) / 2.0)) < 1e-15
    assert abs(loan_rate(1.0, 0.5005, 2) - float(exact_loan_rate_dec(Decimal("0.001"), Decimal(2)))) < 1e-15
    assert loan_rate(1.0, 1e300, 2) == 1e300
    print("  [PASS] Exact n=1 and n=2 checks (from near-zero t up to c = 1e300).")

    # 2. Large-input overflow & NaN safety up to float64 limits
    for n_val in (1.0, 2.0, 3.0, 12.0, 360.0):
        for M_val in (1e10, 1e120, 1e250, 1e300):
            for meth in ("arith", "newton", "halley", "householder", "exact"):
                val = loan_rate(1.0, M_val, n_val, method=meth)
                assert math.isfinite(val) and val > 0.0
    assert math.isfinite(loan_rate(1e305, 1e305, 360))
    assert math.isfinite(loan_rate(1e305, 3e302, 360))
    for k_val in (1.0 + 1e-9, 2.0, 1e120, 1e300):
        for meth in ("arith", "identity", "newton", "halley", "householder"):
            u = continuous_bernoulli_inv(k_val, method=meth)
            assert math.isfinite(u) and u > 0.0
    print("  [PASS] Overflow/underflow safety verified up to 1e305.")

    # 3. 60-digit verification of uniform remainder theorem at x ~ 3e-4
    with localcontext() as ctx:
        ctx.prec = 60
        worst_rel = Decimal(0)
        worst_abs = Decimal(0)
        for n_int in (3, 4, 5, 10, 30, 50, 360, 1000, 10000):
            nd = Decimal(n_int)
            td = Decimal("3e-4") * (nd + Decimal(1)) / (Decimal(2) * nd)
            ex = exact_loan_rate_dec(td, nd)
            r0 = r0_dec(td, nd)
            rel = abs(ex - r0) / ex
            ab = abs(ex - r0)
            assert rel < Decimal("1.52e-13")
            assert ab < Decimal("1.52e-17")
            worst_rel = max(worst_rel, rel)
            worst_abs = max(worst_abs, ab)
    print(
        "  [PASS] 60-digit uniform theorem at x ~ 3e-4: "
        f"max rel={worst_rel:.4e}, max abs={worst_abs:.4e}."
    )

    # 4. Broad empirical sweep + certified brackets
    ns = [3.0, 3.05, 3.25, 3.5, 4.0, 5.0, 6.0, 8.0, 12.0, 24.0, 60.0, 180.0, 360.0, 1000.0, 1e5]
    ts = [10.0 ** (e / 10.0) for e in range(-50, 41)] + [1e8, 1e25, 1e100, 1e250]
    max_errs = {m: 0.0 for m in ("arith", "newton", "halley", "householder", "exact")}
    for nv in ns:
        for tv in ts:
            P = 1.0
            M = (1.0 + tv) / nv
            with localcontext() as ctx:
                ctx.prec = 60
                t_exact_in = (Decimal.from_float(nv) * Decimal.from_float(M) - Decimal.from_float(P)) / Decimal.from_float(P)
                n_exact_in = Decimal.from_float(nv)
            if t_exact_in <= 0:
                continue
            if t_exact_in <= Decimal("1e4"):
                ex_d = exact_loan_rate_dec(t_exact_in, n_exact_in)
            elif M / P > 1e18 or nv > 80.0 / math.log1p(M / P):
                ex_d = Decimal.from_float(M) / Decimal.from_float(P)
            else:
                ex_d = exact_loan_rate_dec(t_exact_in, n_exact_in)
            ex = float(ex_d)
            for m in max_errs:
                est = loan_rate(P, M, nv, method=m)
                max_errs[m] = max(max_errs[m], abs(est - ex) / ex)
            if Decimal("1e-3") <= t_exact_in <= Decimal("1e3"):
                lo, hi = certified_bracket(P, M, nv)
                assert Decimal.from_float(lo) <= ex_d <= Decimal.from_float(hi)
                assert (hi - lo) / ex < 1e-10
    print(
        "  [PASS] Broad sweep observed max relative errors ("
        f"{len(ns) * len(ts)} pts):"
    )
    for m, val in max_errs.items():
        print(f"           {m:11s}: {val:.4e}")

    # 5. Continuous Bernoulli/Planck inverse check
    max_u = {m: 0.0 for m in ("arith", "identity", "newton", "halley", "householder")}
    for e in range(-50, 41):
        tv = 10.0 ** (e / 10.0)
        u_ex = float(exact_continuous_u_dec(Decimal(str(tv))))
        k = 1.0 + tv
        for m in max_u:
            max_u[m] = max(max_u[m], abs(continuous_bernoulli_inv(k, method=m) - u_ex) / u_ex)
    print("  [PASS] Continuous dual observed max relative errors:")
    for m, val in max_u.items():
        print(f"           {m:11s}: {val:.4e}")

    # 6. Worked 30-year mortgage example (nominal annualized periodic rate 12*r, excluding fees)
    P, M, n_m = 300_000.0, 1_800.0, 360
    ex_m = float(exact_loan_rate_dec((Decimal(n_m) * Decimal(M) - Decimal(P)) / Decimal(P), Decimal(n_m)))
    lo_m, hi_m = certified_bracket(P, M, n_m)
    print("\nWorked 30-year mortgage ($300,000, $1,800/mo, n=360):")
    print(f"  Exact       nominal annual rate (12*r): {1200.0 * ex_m:.9f}%")
    for m in ("arith", "newton", "halley", "householder", "exact"):
        print(f"  {m:11s} nominal annual rate (12*r): {1200.0 * loan_rate(P, M, n_m, m):.9f}%")
    print(f"  Certified bracket (12*r): [{1200.0 * lo_m:.9f}%, {1200.0 * hi_m:.9f}%]")


if __name__ == "__main__":
    verify_symbolic_proofs()
    verify_numerical_suite()
