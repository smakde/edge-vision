import streamlit as st
from src.api import solve

st.set_page_config(page_title='Math Engine: SymPy + NumPy', layout='wide')
st.title('Math Engine — SymPy + NumPy')
st.caption('Symbolic steps with Monte Carlo verification. Examples: integral(sin(x)^2, x) | C(10,3) | P(sum_{i=1..3} die() >= 10)')

expr = st.text_input('Expression', value='integral(sin(x)^2, x)')
task = st.selectbox('Task', ['integral', 'combinatorics', 'probability'])

if st.button('Solve'):
    res = solve(expr, task, verify=True)
    st.subheader('Steps')
    for s in res.steps:
        st.write('- ', s)
    st.subheader('Symbolic Result')
    st.code(str(res.symbolic))
    st.subheader('LaTeX')
    st.latex(res.pretty if res.pretty else '')
    if res.mc_check:
        st.subheader('Monte Carlo check')
        st.json(res.mc_check)
