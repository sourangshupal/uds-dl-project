import os

from summarizer.serving import deploy

MAX_TEXT_CHARS = 100_000


class UIConfigError(RuntimeError):
    """The UI is missing required configuration."""


def ui_config() -> tuple[str, str]:
    endpoint = os.environ.get("SAGEMAKER_ENDPOINT_NAME", deploy.ENDPOINT_NAME)
    if not endpoint:
        raise UIConfigError("SAGEMAKER_ENDPOINT_NAME is set but empty")
    region = os.environ.get("AWS_REGION", deploy.REGION)
    return endpoint, region


def invoke_summary(text: str, endpoint: str, region: str) -> dict:
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text exceeds the maximum of {MAX_TEXT_CHARS:,} characters")
    # region is honored implicitly: deploy.client pins the boto3 client to deploy.REGION
    runtime = deploy.client("sagemaker-runtime")
    return deploy.invoke(runtime, text, endpoint)


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, deploy.EndpointStoppedError):
        return ("The summarizer endpoint is stopped. Start it with: "
                "uv run summarizer-endpoint start (takes ~6-8 minutes), then retry.")
    if isinstance(exc, UIConfigError):
        return str(exc)
    if isinstance(exc, ValueError):
        return str(exc)
    return f"Summarization failed: {type(exc).__name__}"


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="CNN DailyMail News Summarizer App", page_icon="📰")
    st.title("FLAN-T5 News Summarizer App")
    st.caption(f"Fine-tuned FLAN-T5 served via SageMaker. Maximum {MAX_TEXT_CHARS:,} characters.")

    try:
        endpoint, region = ui_config()
    except UIConfigError as e:
        st.error(friendly_error(e))
        st.stop()

    text = st.text_area("Paste a news article", height=300,
                        help=f"Up to {MAX_TEXT_CHARS:,} characters")
    if st.button("Summarize", disabled=not text.strip()):
        try:
            with st.spinner("Summarizing…"):
                result = invoke_summary(text, endpoint, region)
        except Exception as e:
            st.error(friendly_error(e))
        else:
            st.subheader("Summary")
            st.write(result["summary"])
            st.caption(f"{result['chunk_count']} chunk(s) · "
                       f"{result['input_tokens']} input tokens · "
                       f"{result['generation_seconds']}s generation")


if __name__ == "__main__":
    main()
