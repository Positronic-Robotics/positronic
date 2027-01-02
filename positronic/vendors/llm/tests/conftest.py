import secrets

import pytest


@pytest.fixture
def anthropic_pool(monkeypatch) -> list[str]:
    """Two live pool keys; each draw takes the first key that the pool still offers."""
    # `test_motion.py` runs without the `llm` extra, which this import needs.
    from positronic.vendors.llm import client  # noqa: PLC0415

    pool = ['test-secret-first-org', 'test-secret-second-org']
    monkeypatch.setattr(client.AnthropicPoolModel, '_dead_keys', set())
    monkeypatch.setattr(secrets, 'choice', lambda keys: keys[0])
    monkeypatch.setenv(client.ANTHROPIC_API_KEYS_ENV, ','.join(pool))
    monkeypatch.delenv('ANTHROPIC_CUSTOM_HEADERS', raising=False)
    return pool
