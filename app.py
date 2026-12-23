# app.py
import streamlit as st
from llm_privacy_shield import PIIDetector, PrivacyShieldPipeline, openai_llm

# ======================================
# Streamlit UI
# ======================================
st.set_page_config(page_title="LLM Privacy Shield", page_icon="🛡️")
st.title("🛡️ LLM Privacy Shield Demo")

ALL_LABELS = ["PERSON", "EMAIL", "PHONE", "SSN", "CREDIT_CARD", "IP_ADDRESS",
              "DATE_OF_BIRTH", "ZIP_CODE", "ORGANIZATION", "LOCATION", "DATE", "SECRET"]


@st.cache_resource
def get_detector():
    # Load the models once, not on every click
    return PIIDetector()


def leaky_llm(masked_text: str) -> str:
    """A badly behaved model that adds contact details it was never given"""
    return openai_llm(masked_text) + " You can also reach our agent at 212-555-0100."


# Keep one pipeline per browser session so placeholders carry across turns
if "pipeline" not in st.session_state:
    st.session_state.pipeline = PrivacyShieldPipeline(get_detector())
pipeline = st.session_state.pipeline

# User input
user_input = st.text_area("Enter text with PII:", height=150)

# Optional: select PII to keep masked
skip_masked_labels = st.multiselect(
    "Keep these PII types masked in the response (optional):",
    ALL_LABELS
)

check_output = st.checkbox("Check the model's reply for PII it was never given", value=True)
simulate_leak = st.checkbox("Simulate a model that leaks a phone number", value=False)

col1, col2 = st.columns(2)
send = col1.button("Send to LLM")
if col2.button("New conversation"):
    pipeline.reset()
    st.success("Conversation placeholders cleared.")

if send and user_input.strip():
    with st.spinner("Processing…"):
        result = pipeline.process(
            user_input=user_input,
            llm_function=leaky_llm if simulate_leak else openai_llm,
            skip_remap=skip_masked_labels,
            check_output=check_output,
            verbose=False
        )

    # Display results
    st.subheader("Masked Input (what the LLM sees)")
    st.code(result['masked_input'])

    st.subheader("LLM Response (masked)")
    st.code(result['llm_response'])

    if result['output_findings']:
        st.warning("Redacted from the reply: " +
                   ", ".join(e.label for e in result['output_findings']))

    st.subheader("Final Output (PII remapped)")
    st.code(result['final_output'])

    if result['skipped_tokens']:
        st.info(f"Kept masked tokens: {', '.join(result['skipped_tokens'])}")
