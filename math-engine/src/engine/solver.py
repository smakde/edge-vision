"""
Math Engine — SymPy + NumPy + SciPy solver.

Supports:
  Integrals:      integral(f(x), x)
  Derivatives:    diff(f(x), x)
  Limits:         limit(f(x), x, point)   — point can be a number or 'oo'
  Combinatorics:  C(n,k)  P(n,k)  factorial(n)
  Probability:    P(sum_{i=1..N} die() >= k)
                  P(binomial(n, p) >= k)
                  P(normal(mu, sigma) > x)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import sympy as sp


# ── Data model ──────────────────────────────────────────────────────────────

@dataclass
class SolveResult:
    task: str
    input: str
    steps: List[str]
    symbolic: Any
    pretty: str                            # LaTeX string
    mc_check: Optional[Dict[str, float]] = field(default=None)
    error: bool = False


def _err(task: str, expr: str, msg: str) -> SolveResult:
    return SolveResult(task=task, input=expr, steps=[f"Error: {msg}"],
                       symbolic=None, pretty="", error=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sympify_safe(s: str, local_dict=None):
    """Parse expression string; raises ValueError on failure."""
    try:
        return sp.sympify(s, locals=local_dict or {}, evaluate=True)
    except Exception as e:
        raise ValueError(f"Cannot parse '{s}': {e}") from e


# ── Integrals ────────────────────────────────────────────────────────────────

def _integral(expr_str: str) -> SolveResult:
    """integral(f, var)  or  integral(f, var, a, b)"""
    s = expr_str.strip()
    m = re.fullmatch(
        r'integral\((.+),\s*([a-zA-Z])\s*(?:,\s*(.+?)\s*,\s*(.+?))?\)',
        s, re.IGNORECASE
    )
    if not m:
        return _err("integral", expr_str, "Expected integral(f(x), x) or integral(f(x), x, a, b)")

    f_str, var_str = m.group(1), m.group(2)
    a_str, b_str = m.group(3), m.group(4)
    var = sp.Symbol(var_str)

    steps = []
    try:
        f = sp.sympify(f_str, locals={var_str: var})
    except Exception as e:
        return _err("integral", expr_str, f"Cannot parse integrand: {e}")

    # Identify common patterns for pedagogical steps
    f_expanded = sp.expand_trig(sp.expand(f))
    if f == sp.sin(var)**2 or f_expanded == sp.sin(var)**2:
        steps.append(f"Identity: sin²({var_str}) = (1 − cos 2{var_str}) / 2")
        steps.append(f"Integrate term-wise: ∫½ d{var_str} − ∫cos(2{var_str})/2 d{var_str}")
    elif f == sp.cos(var)**2 or f_expanded == sp.cos(var)**2:
        steps.append(f"Identity: cos²({var_str}) = (1 + cos 2{var_str}) / 2")
        steps.append(f"Integrate term-wise: ∫½ d{var_str} + ∫cos(2{var_str})/2 d{var_str}")
    elif f == 1 / (1 + var**2):
        steps.append(f"Standard form: ∫1/(1+{var_str}²) d{var_str} = arctan({var_str}) + C")
    elif f == sp.exp(-var**2):
        steps.append(f"Gaussian integral: ∫e^(-{var_str}²) d{var_str} = (√π/2)·erf({var_str}) + C")
    elif isinstance(f, sp.Mul) and any(isinstance(a, sp.exp) for a in f.args):
        steps.append("Integration by parts (or use SymPy directly for product of exp and trig/log)")
    elif isinstance(f, sp.Add):
        steps.append(f"Linearity of integration: split into {len(f.args)} terms")
    else:
        steps.append(f"Apply standard integration rules to: {sp.latex(f)}")

    try:
        if a_str and b_str:
            a = sp.sympify(a_str, locals={var_str: var})
            b = sp.sympify(b_str, locals={var_str: var})
            result = sp.integrate(f, (var, a, b))
            result = sp.simplify(result)
            steps.append(f"Evaluate definite integral from {a_str} to {b_str}")
            latex_out = sp.latex(result)
        else:
            result = sp.integrate(f, var)
            result = sp.simplify(result)
            latex_out = sp.latex(result) + " + C"
    except Exception as e:
        return _err("integral", expr_str, f"Integration failed: {e}")

    return SolveResult(task="integral", input=expr_str, steps=steps,
                       symbolic=result, pretty=latex_out)


# ── Derivatives ──────────────────────────────────────────────────────────────

def _diff(expr_str: str) -> SolveResult:
    """diff(f, var)  or  diff(f, var, n)"""
    s = expr_str.strip()
    m = re.fullmatch(
        r'diff\((.+),\s*([a-zA-Z])\s*(?:,\s*(\d+))?\)',
        s, re.IGNORECASE
    )
    if not m:
        return _err("diff", expr_str, "Expected diff(f(x), x) or diff(f(x), x, n)")

    f_str, var_str = m.group(1), m.group(2)
    order = int(m.group(3)) if m.group(3) else 1
    var = sp.Symbol(var_str)

    steps = []
    try:
        f = sp.sympify(f_str, locals={var_str: var})
    except Exception as e:
        return _err("diff", expr_str, f"Cannot parse expression: {e}")

    # Identify differentiation rule for steps
    if isinstance(f, sp.Mul) and len(f.args) == 2:
        steps.append("Product rule: (uv)' = u'v + uv'")
    elif isinstance(f, sp.Pow) and f.exp != 1:
        steps.append(f"Power rule: d/d{var_str}[{var_str}^n] = n·{var_str}^(n-1)")
    elif isinstance(f, (sp.sin, sp.cos, sp.tan)):
        steps.append(f"Trig derivative: d/d{var_str}[{sp.latex(f)}]")
    elif isinstance(f, sp.exp):
        steps.append(f"Exponential rule: d/d{var_str}[e^u] = e^u · u'")
    elif isinstance(f, sp.log):
        steps.append(f"Log rule: d/d{var_str}[ln(u)] = u'/u")
    elif isinstance(f, sp.Add):
        steps.append(f"Sum rule: differentiate {len(f.args)} terms")
    else:
        steps.append(f"Differentiate: {sp.latex(f)} with respect to {var_str}")

    if order > 1:
        steps.append(f"Apply {order}× (order {order} derivative)")

    try:
        result = sp.diff(f, var, order)
        result = sp.simplify(result)
    except Exception as e:
        return _err("diff", expr_str, f"Differentiation failed: {e}")

    return SolveResult(task="diff", input=expr_str, steps=steps,
                       symbolic=result, pretty=sp.latex(result))


# ── Limits ───────────────────────────────────────────────────────────────────

def _limit(expr_str: str) -> SolveResult:
    """limit(f, var, point)"""
    s = expr_str.strip()
    m = re.fullmatch(
        r'limit\((.+),\s*([a-zA-Z])\s*,\s*(.+?)\)',
        s, re.IGNORECASE
    )
    if not m:
        return _err("limit", expr_str, "Expected limit(f(x), x, point)")

    f_str, var_str, point_str = m.group(1), m.group(2), m.group(3).strip()
    var = sp.Symbol(var_str)

    # Map common aliases
    point_map = {"oo": sp.oo, "inf": sp.oo, "infinity": sp.oo,
                 "-oo": -sp.oo, "-inf": -sp.oo}
    point = point_map.get(point_str.lower())
    if point is None:
        try:
            point = sp.sympify(point_str, locals={var_str: var})
        except Exception as e:
            return _err("limit", expr_str, f"Cannot parse limit point: {e}")

    steps = []
    try:
        f = sp.sympify(f_str, locals={var_str: var})
    except Exception as e:
        return _err("limit", expr_str, f"Cannot parse expression: {e}")

    # Direct substitution check
    try:
        direct = f.subs(var, point)
        if direct not in (sp.nan, sp.zoo) and not direct.has(sp.oo):
            steps.append(f"Direct substitution: {var_str} → {point_str}")
        else:
            steps.append(f"Direct substitution gives indeterminate form — apply L'Hôpital or algebraic simplification")
    except Exception:
        steps.append(f"Evaluate limit as {var_str} → {point_str}")

    try:
        result = sp.limit(f, var, point)
        result = sp.simplify(result)
    except Exception as e:
        return _err("limit", expr_str, f"Limit computation failed: {e}")

    return SolveResult(task="limit", input=expr_str, steps=steps,
                       symbolic=result, pretty=sp.latex(result))


# ── Combinatorics ─────────────────────────────────────────────────────────────

def _combinatorics(expr_str: str) -> SolveResult:
    s = expr_str.strip().replace(" ", "").lower()

    if s.startswith("c(") and s.endswith(")"):
        inside = s[2:-1]
        try:
            n, k = [int(x) for x in inside.split(",")]
        except ValueError:
            return _err("combinatorics", expr_str, "C(n,k) expects two integers")
        steps = [
            "Binomial coefficient: C(n,k) = n! / (k! · (n−k)!)",
            f"C({n},{k}) = {n}! / ({k}! · {n-k}!)",
        ]
        val = sp.binomial(n, k)
        return SolveResult("combinatorics", expr_str, steps, val, sp.latex(val))

    if s.startswith("p(") and s.endswith(")") and "," in s:
        inside = s[2:-1]
        try:
            n, k = [int(x) for x in inside.split(",")]
        except ValueError:
            return _err("combinatorics", expr_str, "P(n,k) expects two integers")
        steps = [
            "Permutations: P(n,k) = n! / (n−k)!",
            f"P({n},{k}) = {n}! / {n-k}!",
        ]
        val = sp.factorial(n) // sp.factorial(n - k)
        return SolveResult("combinatorics", expr_str, steps, val, sp.latex(val))

    if s.startswith("factorial(") and s.endswith(")"):
        inside = s[len("factorial("):-1]
        try:
            n = int(inside)
        except ValueError:
            return _err("combinatorics", expr_str, "factorial(n) expects an integer")
        steps = [f"factorial({n}) = {n} × {n-1} × ... × 1"]
        val = sp.factorial(n)
        return SolveResult("combinatorics", expr_str, steps, val, sp.latex(val))

    return _err("combinatorics", expr_str,
                "Supported: C(n,k), P(n,k), factorial(n)")


# ── Probability ───────────────────────────────────────────────────────────────

def _probability(expr_str: str, mc_n: int = 200_000, seed: int = 42) -> SolveResult:
    s = expr_str.strip().replace(" ", "").lower()
    rng = np.random.default_rng(seed)

    # ── Dice sum ──────────────────────────────────────────────────────────────
    m = re.search(r'sum_\{i=1\.\.(\\d+)\}die\(\)\s*([><=!]+)\s*(\d+)', s)
    if not m:
        m = re.search(r'sum_\{i=1\.\.(\d+)\}die\(\)([><=!]+)(\d+)', s)
    if m:
        n_dice, op_str, k = int(m.group(1)), m.group(2), int(m.group(3))
        op = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
              "<=": lambda a, b: a <= b, "<": lambda a, b: a < b,
              "==": lambda a, b: a == b, "=": lambda a, b: a == b}.get(op_str)
        if op is None:
            return _err("probability", expr_str, f"Unknown operator: {op_str}")

        # Exact enumeration (feasible for ≤5 dice)
        steps = [f"Exact enumeration: {6**n_dice} outcomes ({n_dice} dice × 6 faces)"]
        favorable = sum(1 for outcome in np.ndindex(*([6]*n_dice))
                        if op(sum(x+1 for x in outcome), k))
        total = 6 ** n_dice
        exact = favorable / total
        steps.append(f"Favorable outcomes: {favorable} / {total}")

        # Monte Carlo
        rolls = rng.integers(1, 7, size=(mc_n, n_dice))
        p_hat = float(op(rolls.sum(axis=1), k).mean())
        se = np.sqrt(p_hat * (1 - p_hat) / mc_n)
        mc = {"exact": round(exact, 6), "p_hat": round(p_hat, 6),
              "se": round(se, 6), "ci_95_lo": round(p_hat - 1.96*se, 6),
              "ci_95_hi": round(p_hat + 1.96*se, 6)}
        return SolveResult("probability", expr_str, steps,
                           sp.nsimplify(exact, rational=True),
                           f"{exact:.6f}", mc)

    # ── Binomial ──────────────────────────────────────────────────────────────
    m = re.search(r'binomial\((\d+),\s*([\d.]+)\)\s*([><=!]+)\s*(\d+)', s)
    if m:
        from scipy import stats as scipy_stats
        n, p, op_str, k = int(m.group(1)), float(m.group(2)), m.group(3), int(m.group(4))
        steps = [f"X ~ Binomial(n={n}, p={p})"]
        if op_str == ">=":
            prob = 1 - scipy_stats.binom.cdf(k - 1, n, p)
            steps.append(f"P(X ≥ {k}) = 1 − CDF({k-1})")
        elif op_str == ">":
            prob = 1 - scipy_stats.binom.cdf(k, n, p)
            steps.append(f"P(X > {k}) = 1 − CDF({k})")
        elif op_str in ("==", "="):
            prob = scipy_stats.binom.pmf(k, n, p)
            steps.append(f"P(X = {k}) = PMF({k})")
        elif op_str == "<=":
            prob = scipy_stats.binom.cdf(k, n, p)
            steps.append(f"P(X ≤ {k}) = CDF({k})")
        else:
            return _err("probability", expr_str, f"Unknown operator: {op_str}")

        # MC check
        samples = rng.binomial(n, p, size=mc_n)
        op_fn = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
                 "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
                 "=": lambda a, b: a == b}[op_str]
        p_hat = float(op_fn(samples, k).mean())
        se = np.sqrt(p_hat * (1 - p_hat) / mc_n)
        mc = {"exact": round(float(prob), 6), "p_hat": round(p_hat, 6),
              "se": round(se, 6)}
        return SolveResult("probability", expr_str, steps,
                           sp.Float(prob), f"{prob:.6f}", mc)

    # ── Normal ────────────────────────────────────────────────────────────────
    m = re.search(r'normal\(([-\d.]+),\s*([\d.]+)\)\s*([><=!]+)\s*([-\d.]+)', s)
    if m:
        from scipy import stats as scipy_stats
        mu, sigma, op_str, x = float(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))
        steps = [f"X ~ Normal(μ={mu}, σ={sigma})",
                 f"Standardise: Z = (X − {mu}) / {sigma}"]
        z = (x - mu) / sigma
        steps.append(f"Z = ({x} − {mu}) / {sigma} = {z:.4f}")
        if op_str == ">":
            prob = 1 - scipy_stats.norm.cdf(z)
            steps.append(f"P(Z > {z:.4f}) = 1 − Φ({z:.4f})")
        elif op_str == "<":
            prob = scipy_stats.norm.cdf(z)
            steps.append(f"P(Z < {z:.4f}) = Φ({z:.4f})")
        elif op_str == ">=":
            prob = 1 - scipy_stats.norm.cdf(z)
            steps.append(f"P(Z ≥ {z:.4f}) ≈ 1 − Φ({z:.4f})")
        else:
            return _err("probability", expr_str, f"Unknown operator: {op_str}")

        samples = rng.normal(mu, sigma, size=mc_n)
        op_fn = {">": lambda a, b: a > b, "<": lambda a, b: a < b,
                 ">=": lambda a, b: a >= b}[op_str]
        p_hat = float(op_fn(samples, x).mean())
        se = np.sqrt(p_hat * (1 - p_hat) / mc_n)
        mc = {"exact": round(float(prob), 6), "p_hat": round(p_hat, 6), "se": round(se, 6)}
        return SolveResult("probability", expr_str, steps,
                           sp.Float(prob), f"{prob:.6f}", mc)

    return _err("probability", expr_str,
                "Supported: P(sum_{i=1..N} die() >= k), P(binomial(n,p) >= k), P(normal(mu,sigma) > x)")


# ── Auto-detect + public API ──────────────────────────────────────────────────

def _detect_task(expr: str) -> str:
    s = expr.strip().lower().replace(" ", "")
    if s.startswith("integral("):     return "integral"
    if s.startswith("diff("):         return "diff"
    if s.startswith("limit("):        return "limit"
    if s.startswith(("c(", "p(", "factorial(")) and not s.startswith("p(sum") and not s.startswith("p(binomial") and not s.startswith("p(normal"):
        return "combinatorics"
    if s.startswith("p("):            return "probability"
    return "unknown"


def solve(expr: str, task: str = "auto") -> SolveResult:
    """
    Solve a mathematical expression.

    Parameters
    ----------
    expr : str   The expression to solve.
    task : str   One of: auto, integral, diff, limit, combinatorics, probability
    """
    if task == "auto":
        task = _detect_task(expr)

    dispatch = {
        "integral":      _integral,
        "diff":          _diff,
        "limit":         _limit,
        "combinatorics": _combinatorics,
        "probability":   _probability,
    }
    fn = dispatch.get(task)
    if fn is None:
        return _err(task, expr, f"Unknown task '{task}'. Supported: {list(dispatch)}")
    return fn(expr)
