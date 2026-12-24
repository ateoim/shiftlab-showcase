"""ShiftLab standalone public showcase entry point. Run: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="ShiftLab — Mining Forecast Review", page_icon="⛏", layout="wide")
st.navigation([
    st.Page("views/shiftlab.py", title="ShiftLab review", icon=":material/science:", default=True),
]).run()
