"""Tests for math-engine solver."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import sympy as sp
import pytest
from src.engine.solver import solve


# ── Integrals ────────────────────────────────────────────────────────────────

def test_integral_sin_squared():
    r = solve("integral(sin(x)^2, x)")
    assert not r.error
    assert r.symbolic is not None
    # Derivative of result should equal sin(x)^2
    x = sp.Symbol("x")
    assert sp.simplify(sp.diff(r.symbolic, x) - sp.sin(x)**2) == 0

def test_integral_polynomial():
    r = solve("integral(x^3 - 2*x + 1, x)")
    assert not r.error
    x = sp.Symbol("x")
    assert sp.simplify(sp.diff(r.symbolic, x) - (x**3 - 2*x + 1)) == 0

def test_integral_arctan():
    r = solve("integral(1/(1+x^2), x)")
    assert not r.error
    assert r.symbolic == sp.atan(sp.Symbol("x"))

def test_integral_definite():
    r = solve("integral(x^2, x, 0, 1)")
    assert not r.error
    assert sp.simplify(r.symbolic - sp.Rational(1, 3)) == 0

def test_integral_bad_input():
    r = solve("integral(badparse$$, x)")
    assert r.error or r.symbolic is None


# ── Derivatives ──────────────────────────────────────────────────────────────

def test_diff_sin_squared():
    r = solve("diff(sin(x)^2, x)")
    assert not r.error
    x = sp.Symbol("x")
    assert sp.simplify(r.symbolic - sp.sin(2*x)) == 0

def test_diff_polynomial():
    r = solve("diff(x^3 - 2*x + 1, x)")
    assert not r.error
    x = sp.Symbol("x")
    assert sp.simplify(r.symbolic - (3*x**2 - 2)) == 0

def test_diff_second_order():
    r = solve("diff(x^4, x, 2)")
    assert not r.error
    x = sp.Symbol("x")
    assert sp.simplify(r.symbolic - 12*x**2) == 0

def test_diff_product_rule():
    r = solve("diff(exp(x)*log(x), x)")
    assert not r.error
    assert r.symbolic is not None

def test_diff_bad_input():
    r = solve("diff(, x)")
    assert r.error


# ── Limits ───────────────────────────────────────────────────────────────────

def test_limit_sinc():
    r = solve("limit(sin(x)/x, x, 0)")
    assert not r.error
    assert r.symbolic == 1

def test_limit_e():
    r = solve("limit((1 + 1/x)**x, x, oo)")
    assert not r.error
    assert r.symbolic == sp.E

def test_limit_polynomial():
    r = solve("limit(x^2, x, 2)")
    assert not r.error
    assert r.symbolic == 4


# ── Combinatorics ─────────────────────────────────────────────────────────────

def test_combinations():
    r = solve("C(10,3)")
    assert not r.error
    assert int(r.symbolic) == 120

def test_permutations():
    r = solve("P(5,2)")
    assert not r.error
    assert int(r.symbolic) == 20

def test_factorial():
    r = solve("factorial(5)")
    assert not r.error
    assert int(r.symbolic) == 120

def test_combinations_large():
    r = solve("C(52,5)")
    assert not r.error
    assert int(r.symbolic) == 2598960


# ── Probability ───────────────────────────────────────────────────────────────

def test_probability_binomial():
    r = solve("P(binomial(10, 0.3) >= 4)")
    assert not r.error
    assert r.mc_check is not None
    assert 0.0 <= float(r.symbolic) <= 1.0
    # Known value ≈ 0.3504
    assert abs(float(r.symbolic) - 0.3504) < 0.01

def test_probability_normal():
    r = solve("P(normal(0,1) > 1.96)")
    assert not r.error
    # Should be ≈ 0.025
    assert abs(float(r.symbolic) - 0.025) < 0.002

def test_probability_mc_check_present():
    r = solve("P(sum_{i=1..3} die() >= 10)")
    assert not r.error
    assert r.mc_check is not None
    assert "exact" in r.mc_check
    assert abs(r.mc_check["exact"] - r.mc_check["p_hat"]) < 0.01

def test_probability_bad_input():
    r = solve("P(unknown_distribution(5) > 3)")
    assert r.error or r.symbolic is None
