import streamlit as st
from backend import lawbot_agent

# Page Configuration
st.set_page_config(
    page_title="LawBot - AI Legal Assistant",
    page_icon="⚖️",
    layout="wide"
)

# Application Title
st.title("⚖️ LawBot")
st.subheader("AI Legal Information Assistant")

st.write(
    "Understand legal documents and get legal information "
    "using Artificial Intelligence."
)

st.divider()

# User Input
user_input = st.text_area(
    "Enter your legal question",
    placeholder="Example: Explain consumer rights..."
)

# Submit Button
if st.button("Ask LawBot"):

    if user_input.strip():

        with st.spinner("LawBot is thinking..."):

            answer = lawbot_agent(user_input)

        st.subheader("LawBot Response")
        st.write(answer)

    else:
        st.warning("Please enter a question.")