import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from src.engine.solver import solve

st.set_page_config(page_title="Math Engine", layout="wide", page_icon="🧮")
st.title("Math Engine 🧮")
st.caption("SymPy + NumPy + SciPy — symbolic steps with Monte Carlo verification")

# ── Sidebar: examples ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Examples")
    examples = {
        "Integrals": [
            "integral(sin(x)^2, x)",
            "integral(x^3 - 2*x + 1, x)",
            "integral(1/(1+x^2), x)",
            "integral(exp(-x^2), x)",
            "integral(cos(x)*exp(x), x)",
            "integral(sin(x)^2, x, 0, pi)",
        ],
        "Derivatives": [
            "diff(sin(x)^2, x)",
            "diff(x^3 - 2*x + 1, x)",
            "diff(exp(x)*log(x), x)",
            "diff(sin(x)/cos(x), x)",
            "diff(x**5, x, 3)",
        ],
        "Limits": [
            "limit(sin(x)/x, x, 0)",
            "limit((1 + 1/x)**x, x, oo)",
            "limit(x^2, x, 2)",
            "limit((x^2-1)/(x-1), x, 1)",
        ],
        "Combinatorics": [
            "C(10,3)",
            "P(5,2)",
            "factorial(10)",
            "C(52,5)",
        ],
        "Probability": [
            "P(sum_{i=1..3} die() >= 10)",
            "P(binomial(10, 0.3) >= 4)",
            "P(normal(0,1) > 1.96)",
            "P(normal(100, 15) > 130)",
        ],
    }

    selected = None
    for category, exprs in examples.items():
        st.subheader(category)
        for ex in exprs:
            if st.button(ex, key=ex, use_container_width=True):
                selected = ex

    with st.expander("Syntax reference"):
        st.markdown("""
| Type | Syntax |
|------|--------|
| Integral | `integral(f(x), x)` |
| Definite | `integral(f(x), x, a, b)` |
| Derivative | `diff(f(x), x)` |
| nth order | `diff(f(x), x, n)` |
| Limit | `limit(f(x), x, point)` |
| Combinations | `C(n, k)` |
| Permutations | `P(n, k)` |
| Factorial | `factorial(n)` |
| Dice prob | `P(sum_{i=1..N} die() >= k)` |
| Binomial | `P(binomial(n, p) >= k)` |
| Normal | `P(normal(mu, sigma) > x)` |
        """)

# ── Main ──────────────────────────────────────────────────────────────────────
default_expr = selected if selected else st.session_state.get("expr", "integral(sin(x)^2, x)")
expr = st.text_input("Expression", value=default_expr, key="expr")
task = st.selectbox("Task (or Auto-detect)", ["auto", "integral", "diff", "limit", "combinatorics", "probability"])

if st.button("Solve ▶", type="primary") or selected:
    with st.spinner("Solving..."):
        res = solve(expr, task)

    if res.error:
        st.error(res.steps[0])
    else:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Solution Steps")
            for i, step in enumerate(res.steps, 1):
                st.markdown(f"**{i}.** {step}")

        with col2:
            st.subheader("Result")
            if res.pretty:
                st.latex(res.pretty)
            st.code(str(res.symbolic), language="python")

        if res.mc_check:
            st.divider()
            st.subheader("Monte Carlo Verification")
            mc = res.mc_check
            cols = st.columns(len(mc))
            labels = {"exact": "Exact", "p_hat": "MC Estimate",
                      "se": "Std Error", "ci_95_lo": "95% CI Low",
                      "ci_95_hi": "95% CI High"}
            for col, (k, v) in zip(cols, mc.items()):
                col.metric(labels.get(k, k), f"{v:.6f}")

            # Distribution bar chart for binomial
            if "binomial" in expr.lower():
                import re, numpy as np
                m = re.search(r'binomial\((\d+),\s*([\d.]+)\)', expr.lower())
                if m:
                    import scipy.stats as stats
                    n_b, p_b = int(m.group(1)), float(m.group(2))
                    k_vals = list(range(n_b + 1))
                    pmf_vals = [float(stats.binom.pmf(k, n_b, p_b)) for k in k_vals]
                    import pandas as pd
                    st.bar_chart(pd.DataFrame({"P(X=k)": pmf_vals}, index=k_vals))
