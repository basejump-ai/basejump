"""The model both arms use, and the baseline's direct call to it with the openai SDK (no basejump-core).

The baseline makes the same request basejump-core's agent makes for the model (AICatalog.get_azure_llm):

- gpt-6-astra: the Responses API on the Azure resource's OpenAI-compatible v1 endpoint, through llama-index's
  OpenAIResponses as subclassed by ReasoningOpenAIResponses. Sent: model (the deployment name), input (the system
  message with role "developer", as llama-index converts it for the Responses API), max_output_tokens, store=False,
  truncation="disabled", tools=[] and include/instructions/metadata/previous_response_id/user as null.
  ReasoningOpenAIResponses removes temperature and top_p, and llama-index sends no reasoning setting for this model
  (reasoning_effort is only sent for its O1 model list), so the model's default reasoning effort applies to both arms.
- any other Azure model (gpt-4.1 for the plumbing runs): Azure chat completions with api_version 2024-12-01-preview
  (basejump.demo.settings), temperature 0 and max_tokens.

The API timeout and retry count are set to the same values for both arms (llama-index defaults to 60 seconds and 3
retries, too short for a long answer; the harness's LLM is patched in harness.py).
"""

import time
from dataclasses import dataclass, field
from typing import Any, Optional, cast

from openai import AsyncAzureOpenAI, AsyncOpenAI

from benchmarks.spider2_dbt.common import ENV

GPT6_ASTRA = "gpt-6-astra"
LARGE_MODEL_API_VERSION = "2024-12-01-preview"


@dataclass
class ModelConfig:
    model: str  # the AIModelSchema value, e.g. gpt-6-astra or gpt-4.1
    deployment: str
    max_output_tokens: int
    timeout: float
    max_retries: int = 3
    # Which .env keys hold the endpoint and key: BASEJUMP_AZURE_<resource>_MODEL_ENDPOINT / _KEY. Only the name is kept
    # here (the config is written to the run's meta file), the values are read when a client is built
    resource: str = "LARGE"

    @property
    def responses_api(self) -> bool:
        return self.model == GPT6_ASTRA

    @property
    def endpoint(self) -> str:
        return ENV.get(f"BASEJUMP_AZURE_{self.resource}_MODEL_ENDPOINT") or ""

    @property
    def api_key(self) -> str:
        return ENV.get(f"BASEJUMP_AZURE_{self.resource}_MODEL_KEY") or ""

    def label(self) -> str:
        return f"{self.model} (deployment {self.deployment}, {'Responses' if self.responses_api else 'chat'} API)"


def resource_for(model: str) -> str:
    """GPT-6 Astra is on its own Azure resource (BASEJUMP_AZURE_ASTRA_MODEL_*); other models on the large model's."""
    return "ASTRA" if model == GPT6_ASTRA else "LARGE"


def default_deployment(model: str) -> str:
    return ENV.get(f"BASEJUMP_AZURE_{resource_for(model)}_MODEL_DEPLOY_NAME") or model


def usage_dict(usage, model: Optional[str], seconds: float) -> dict:
    """Normalize the raw usage of a chat completions or Responses call: input, output, cached and reasoning tokens."""
    if usage is None:
        return {"model": model, "input": 0, "output": 0, "cached": 0, "reasoning": 0, "seconds": seconds}
    raw = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    if "input_tokens" in raw:  # Responses API
        details_in = raw.get("input_tokens_details") or {}
        details_out = raw.get("output_tokens_details") or {}
        return {
            "model": model,
            "input": raw.get("input_tokens") or 0,
            "output": raw.get("output_tokens") or 0,
            "cached": details_in.get("cached_tokens") or 0,
            "reasoning": details_out.get("reasoning_tokens") or 0,
            "seconds": seconds,
        }
    details_in = raw.get("prompt_tokens_details") or {}
    details_out = raw.get("completion_tokens_details") or {}
    return {
        "model": model,
        "input": raw.get("prompt_tokens") or 0,
        "output": raw.get("completion_tokens") or 0,
        "cached": details_in.get("cached_tokens") or 0,
        "reasoning": details_out.get("reasoning_tokens") or 0,
        "seconds": seconds,
    }


@dataclass
class DirectModel:
    """The baseline's model: one call per round with the whole conversation so far, no tools."""

    config: ModelConfig
    calls: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        endpoint = self.config.endpoint
        key = self.config.api_key
        self._client: AsyncOpenAI | AsyncAzureOpenAI
        if self.config.responses_api:
            self._client = AsyncOpenAI(
                base_url=f"{endpoint.rstrip('/')}/openai/v1/",
                api_key=key,
                timeout=self.config.timeout,
                max_retries=self.config.max_retries,
            )
        else:
            self._client = AsyncAzureOpenAI(
                azure_endpoint=endpoint,
                api_key=key,
                api_version=LARGE_MODEL_API_VERSION,
                timeout=self.config.timeout,
                max_retries=self.config.max_retries,
            )

    async def chat(self, messages: list[dict]) -> str:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]. Returns the answer text."""
        start = time.monotonic()
        if self.config.responses_api:
            response = await self._client.responses.create(
                model=self.config.deployment,
                input=cast(
                    Any,
                    [
                        {"role": "developer" if m["role"] == "system" else m["role"], "content": m["content"]}
                        for m in messages
                    ],
                ),
                stream=False,
                include=None,
                instructions=None,
                max_output_tokens=self.config.max_output_tokens,
                metadata=None,
                previous_response_id=None,
                store=False,
                tools=[],
                truncation="disabled",
                user=cast(Any, None),
            )
            self.calls.append(usage_dict(response.usage, response.model, time.monotonic() - start))
            return response.output_text or ""
        assert isinstance(self._client, AsyncAzureOpenAI)
        completion = await self._client.chat.completions.create(
            model=self.config.deployment,
            messages=cast(Any, messages),
            temperature=0,
            max_tokens=self.config.max_output_tokens,
        )
        self.calls.append(usage_dict(completion.usage, completion.model, time.monotonic() - start))
        return completion.choices[0].message.content or ""

    async def close(self) -> None:
        await self._client.close()
