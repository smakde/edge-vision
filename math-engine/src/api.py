from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import sympy as sp

@dataclass
class SolveResult:
    task: str
    input: str
    steps: List[str]
    symbolic: Any
    pretty: str
    mc_check: Optional[Dict[str, float]] = None

def _integral_pipeline(expr_str: str) -> SolveResult:
    # Supports: integral(sin(x)^2, x) as MVP example
    x = sp.symbols('x')
    expr_str = expr_str.strip().lower().replace(' ', '')

    steps = []
    if expr_str in ('integral(sin(x)^2,x)', '∫sin(x)^2dx'):
        steps.append('Use identity: sin^2 x = (1 - cos 2x)/2')
        integrand = (1 - sp.cos(2*x)) / 2
        steps.append('Integrate term-wise: ∫(1/2)dx - ∫(cos 2x)/2 dx')
        F = sp.integrate(integrand, x)
        F_simplified = sp.simplify(F)
        return SolveResult(
            task='integral',
            input=expr_str,
            steps=steps,
            symbolic=F_simplified,
            pretty=sp.latex(F_simplified) + ' + C'
        )
    else:
        # Generic SymPy fallback
        try:
            # Very light parser: integral(f(x), x)
            if expr_str.startswith('integral(') and expr_str.endswith(')'):
                inside = expr_str[len('integral('):-1]
                f_str, var_str = inside.rsplit(',', 1)
                var = sp.symbols(var_str)
                f = sp.sympify(f_str)
                F = sp.integrate(f, var)
                return SolveResult(
                    task='integral', input=expr_str,
                    steps=['SymPy integrate()'],
                    symbolic=F, pretty=sp.latex(F) + ' + C'
                )
        except Exception as e:
            return SolveResult(task='integral', input=expr_str, steps=[f'Error: {e}'], symbolic=None, pretty='')
        return SolveResult(task='integral', input=expr_str, steps=['Unrecognized integral pattern'], symbolic=None, pretty='')

def _combinatorics_pipeline(expr_str: str) -> SolveResult:
    # Supports: C(n,k) and P(n,k)
    expr_str = expr_str.strip().replace(' ', '')
    steps = []
    if expr_str.startswith('c(') and expr_str.endswith(')'):
        inside = expr_str[2:-1]
        n, k = [int(x) for x in inside.split(',')]
        steps.append('Use binomial coefficient: C(n,k) = n!/(k!(n-k)!)')
        val = sp.binomial(n, k)
        return SolveResult('combinatorics', expr_str, steps, val, sp.latex(val))
    if expr_str.startswith('p(') and expr_str.endswith(')'):
        inside = expr_str[2:-1]
        n, k = [int(x) for x in inside.split(',')]
        steps.append('Use permutations: P(n,k) = n!/(n-k)!')
        val = sp.factorial(n) / sp.factorial(n-k)
        val = sp.simplify(val)
        return SolveResult('combinatorics', expr_str, steps, val, sp.latex(val))
    return SolveResult('combinatorics', expr_str, ['Unrecognized combinatorics pattern'], None, '')

def _probability_pipeline(expr_str: str, mc_n: int = 200_000, seed: int = 42) -> SolveResult:
    # Supports: P(sum_{i=1..3} die() >= 10)
    expr = expr_str.strip().replace(' ', '')
    steps = []
    if expr.lower() in ('p(sum_{i=1..3}die()>=10)', 'p(sum_{i=1..3}die()\u226510)'):
        steps.append('Exact enumeration over 6^3 outcomes')
        total = 6**3
        favorable = 0
        for a in range(1,7):
            for b in range(1,7):
                for c in range(1,7):
                    if a+b+c >= 10:
                        favorable += 1
        exact = favorable / total
        # Monte Carlo
        rng = np.random.default_rng(seed)
        rolls = rng.integers(1, 7, size=(mc_n, 3))
        p_hat = (rolls.sum(axis=1) >= 10).mean()
        # Approx 95% CI for p_hat (normal approx)
        se = np.sqrt(p_hat*(1-p_hat)/mc_n)
        mc = {'p_hat': float(p_hat), 'se': float(se), 'lo': float(p_hat-1.96*se), 'hi': float(p_hat+1.96*se), 'exact': float(exact)}
        return SolveResult('probability', expr_str, steps+['Monte Carlo check (NumPy)'], sp.nsimplify(exact), f'{exact:.6f}', mc)
    return SolveResult('probability', expr_str, ['Unrecognized probability pattern'], None, '')

def solve(expr: str, task: str, verify: bool = True) -> SolveResult:
    task = task.lower()
    if task == 'integral':
        return _integral_pipeline(expr)
    if task == 'combinatorics':
        return _combinatorics_pipeline(expr)
    if task == 'probability':
        return _probability_pipeline(expr)
    return SolveResult(task, expr, ['Unsupported task'], None, '')
