"""Small HTTP client shared by the Streamlit interface and its tests."""
import requests
from pydantic import ValidationError
from summarizer.inference.schemas import SummarizeResponse


class APIError(Exception):
    pass


def api_ready(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url.rstrip('/')}/health", timeout=2)
        return response.ok and response.json() == {"status": "ok"}
    except (requests.RequestException, ValueError):
        return False


def summarize_article(base_url: str, text: str) -> SummarizeResponse:
    try:
        response = requests.post(f"{base_url.rstrip('/')}/summarize", json={"text": text}, timeout=(5, 300))
        response.raise_for_status()
        return SummarizeResponse.model_validate(response.json())
    except requests.Timeout as exc:
        raise APIError("The request timed out. Try a shorter article.") from exc
    except requests.ConnectionError as exc:
        raise APIError("Cannot reach the summarization API. Start the API and try again.") from exc
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 422:
            raise APIError("The API could not accept this article. Check its length and content.") from exc
        raise APIError("The API returned an error. Check the API terminal for details.") from exc
    except (requests.RequestException, ValueError, ValidationError) as exc:
        raise APIError("The API returned an unexpected response. Check the API terminal for details.") from exc
