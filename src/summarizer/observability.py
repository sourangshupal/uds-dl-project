"""Opt-in Logfire instrumentation for command-line jobs and the API."""
import functools
import logging
import os

import logfire

_configured = False
_enabled = False


def configure_observability() -> bool:
    global _configured, _enabled
    if _configured:
        return _enabled
    _enabled = bool(os.getenv("LOGFIRE_TOKEN", "").strip())
    logfire.configure(send_to_logfire=_enabled, console=False, service_name="uds-summarizer", inspect_arguments=False)
    if _enabled:
        logger = logging.getLogger("summarizer")
        logger.addHandler(logfire.LogfireLoggingHandler())
        logger.setLevel(logging.INFO)
    _configured = True
    return _enabled


def instrument_api(app):
    if configure_observability():
        # FastAPI's default instrumentation captures validated arguments and errors,
        # which can contain article text. Drop both before they reach Logfire.
        logfire.instrument_fastapi(app, capture_headers=False, request_attributes_mapper=lambda request, attributes: None)


def flush_observability():
    if _enabled:
        logfire.force_flush()


def observed(name):
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            enabled = configure_observability()
            try:
                if enabled:
                    with logfire.span(name):
                        return func(*args, **kwargs)
                return func(*args, **kwargs)
            finally:
                flush_observability()
        return wrapper
    return decorate
