"""Local news summarization UI; the model stays in the separate API service."""
import os
import streamlit as st
from summarizer.ui_client import APIError, api_ready, summarize_article

st.set_page_config(page_title="News Summarizer", page_icon="📰", layout="centered")
base_url = os.getenv("SUMMARIZER_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.title("News Summarizer")
st.caption("Turn a news article into a concise summary.")
with st.sidebar:
    st.subheader("Service status")
    if api_ready(base_url):
        st.success("API connected")
    else:
        st.warning("API unavailable. Start the API, then refresh this page.")
    st.caption("Long articles are summarized in sections and combined.")

with st.form("summary_form"):
    article = st.text_area("Article", height=280, max_chars=100000, placeholder="Paste a news article here…")
    submitted = st.form_submit_button("Summarize", type="primary", use_container_width=True)

if submitted:
    st.session_state.pop("summary_result", None)
    if not article.strip():
        st.warning("Paste an article before summarizing.")
    else:
        try:
            with st.spinner("Summarizing your article…"):
                st.session_state["summary_result"] = summarize_article(base_url, article)
        except APIError as exc:
            st.error(str(exc))

result = st.session_state.get("summary_result")
if result is not None:
    st.subheader("Summary")
    st.text_area("Generated summary", value=result.summary, height=220, disabled=True, label_visibility="collapsed")
    left, middle, right = st.columns(3)
    left.metric("Input tokens", result.input_tokens)
    middle.metric("Sections", result.chunk_count)
    right.metric("Generation time", f"{result.generation_seconds:.2f} s")
    st.download_button("Download summary", result.summary, file_name="summary.txt", mime="text/plain")
    st.caption("Check names, numbers, and other important facts against the original article.")
