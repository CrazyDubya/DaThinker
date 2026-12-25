import httpx

from dathinker.openrouter import OpenRouterClient


def test_tls_verification_is_not_disabled(monkeypatch):
    seen = {}
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: seen.update(kwargs))
    OpenRouterClient(api_key="test-key")._create_client()
    assert seen.get("verify", True) is not False
