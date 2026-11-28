"""Keeps the test suite off the real AI services. Importing this module applies the settings.

basejump.demo.settings reads the Azure OpenAI endpoints and keys from the environment when it is imported, and
basejump.demo loads them from .env if they aren't already set. So this module must be imported before
basejump.demo. It sets placeholders that point at a closed local port, which take precedence over .env: with them
the suite runs without any keys, and a call that slips past the fake models in test_support/fake_ai.py fails
right away rather than reaching Azure.

Set BASEJUMP_TEST_REAL_AI=1 to leave the environment alone and call the models configured in .env.

The database and Redis settings are not touched: they come from .env or the environment, as they do for the demo.
"""

import os

# True when the tests call the real models (tests/conftest.py then leaves the model catalog unpatched)
USING_REAL_AI = os.environ.get("BASEJUMP_TEST_REAL_AI") == "1"

# Nothing listens on port 9, so a request to it is refused
UNUSED_ENDPOINT = "http://localhost:9"

FAKE_AI_ENV = {
    f"BASEJUMP_AZURE_{model}_MODEL_{setting}": value
    for model in ("EMBEDDING", "SMALL", "LARGE")
    for setting, value in (("ENDPOINT", UNUSED_ENDPOINT), ("KEY", "unused"), ("DEPLOY_NAME", "unused"))
}

if not USING_REAL_AI:
    os.environ.update(FAKE_AI_ENV)
