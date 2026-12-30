"""API keys stay on the server: the Streamlit page must never render them."""

import pytest
from streamlit.testing.v1 import AppTest

import rag

GROQ = "gsk_test_secret_value"
GEMINI = "gemini_test_secret_value"


class FakePipeline:
    metas = []
    ids = []
    live_client = None
    calls = []

    def cache_stats(self):
        return {"hits": 0, "misses": 0, "entries": 0, "size": 0}

    def answer(self, question, **kwargs):
        FakePipeline.calls.append(kwargs)
        return {"answer": "Try muesli.", "sources": [], "confidence_score": 0.9, "context": ""}


@pytest.fixture
def app(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    FakePipeline.calls = []
    monkeypatch.setattr(rag, "RAGPipeline", FakePipeline)
    monkeypatch.setenv("GROQ_API_KEY", GROQ)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI)
    yield AppTest.from_file("../app.py", default_timeout=30)
    st.cache_resource.clear()


def test_keys_are_not_sent_to_the_browser(app):
    app.run()
    assert not app.exception
    page = "".join(str(node.proto) for node in app.main) + "".join(
        str(node.proto) for node in app.sidebar
    )
    assert GROQ not in page
    assert GEMINI not in page
    assert not [t.label for t in app.text_input if "key" in t.label.lower()]


def test_question_uses_the_server_key(app):
    app.run()
    app.chat_input[0].set_value("healthy cereal").run()
    assert not app.exception
    assert FakePipeline.calls[0]["groq_api_key"] == GROQ
    assert FakePipeline.calls[0]["gemini_api_key"] == GEMINI
