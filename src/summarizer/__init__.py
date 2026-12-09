"""Local-first text summarization."""

# Load before Hugging Face and other SDKs import their environment configuration.
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path.cwd() / ".env", override=False)
