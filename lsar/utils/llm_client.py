"""Unified LLM client supporting Anthropic and OpenAI backends.

Provides a consistent interface for text generation and structured
JSON output across different LLM providers.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Protocol, runtime_checkable

from lsar.utils.logger import get_logger
from lsar.utils.retry import TruncatedResponseError, retry_api_call

logger = get_logger("lsar.llm_client")

#: Stop/finish reasons that mean "the model ran out of room", across the
#: OpenAI-compatible ("length") and Anthropic-style ("max_tokens") APIs.
_TRUNCATION_REASONS = {"length", "max_tokens", "MAX_TOKENS"}

# K1: measured token usage for the current review, collected here
# because the clients are constructed deep inside the stage objects and
# have no route to the run directory. LSARPipeline drains this after
# each review and writes it next to the report. Prompt and completion
# are kept SEPARATE - they are priced differently, so a summed count
# cannot be turned into a defensible cost.
_USAGE_LOG: list = []


def reset_usage_log() -> None:
    """Start a fresh measurement window (called per review)."""
    _USAGE_LOG.clear()


def drain_usage_log() -> list:
    """Return and clear everything measured since the last reset."""
    out = list(_USAGE_LOG)
    _USAGE_LOG.clear()
    return out


def _meter(response, model: str, provider: str, stage: str = "") -> None:
    """Record one call's usage. Never raises into the caller."""
    try:
        usage = getattr(response, "usage", None)
        if usage is None:
            return

        def _get(*names):
            for n in names:
                v = getattr(usage, n, None)
                if isinstance(v, (int, float)):
                    return int(v)
            return 0

        cached = _get("prompt_cache_hit_tokens", "cache_read_input_tokens")
        if not cached:
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached = int(getattr(details, "cached_tokens", 0) or 0)
        _USAGE_LOG.append({
            "provider": provider,
            "model": model,
            "stage": stage,
            "prompt_tokens": _get("prompt_tokens", "input_tokens"),
            "completion_tokens": _get("completion_tokens", "output_tokens"),
            "cached_prompt_tokens": cached,
        })
    except Exception:  # noqa: BLE001 - metering is never fatal
        pass


def _guard_response(
    text: str, stop_reason: object, model: str, max_tokens: int, provider: str
) -> None:
    """Raise when a response is empty or was cut off by the token cap.

    J1: every client used to return partial text silently. Because the
    review template emits Strengths before Weaknesses, a capped review
    keeps the praise and loses the criticism, and the scorer grades on
    what survived — measured at +0.83 inflation across 21% of all
    reviews. Raising lets @retry_api_call retry, and makes a persistent
    truncation a visible failure instead of a quiet high score.
    """
    if not (text or "").strip():
        raise TruncatedResponseError(
            f"empty response from {provider} model {model} "
            f"(stop_reason={stop_reason!r})"
        )
    if stop_reason in _TRUNCATION_REASONS:
        raise TruncatedResponseError(
            f"{provider} model {model} hit the {max_tokens}-token cap and "
            f"was cut off after {len(text)} chars; raise max_tokens for "
            f"this stage rather than accepting a partial answer"
        )


@runtime_checkable
class LLMClient(Protocol):
    """Protocol defining the unified LLM interface."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> str:
        """Generate a text response from the LLM.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system-level instructions.
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature (lower = more deterministic).

        Returns:
            The LLM's text response.
        """
        ...

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict:
        """Generate a structured JSON response from the LLM.

        Args:
            prompt: The user prompt (should request JSON output).
            system_prompt: Optional system-level instructions.
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature.

        Returns:
            Parsed JSON as a dictionary.
        """
        ...


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling code fences.

    Args:
        text: Raw LLM response that may contain JSON wrapped in
            markdown code fences or surrounded by text.

    Returns:
        Parsed JSON dictionary.

    Raises:
        json.JSONDecodeError: If no valid JSON can be extracted.
    """
    # Try direct parse first
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from code fences
    fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try finding JSON object in the text
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # Try finding JSON array in the text
    bracket_match = re.search(r"\[[\s\S]*\]", text)
    if bracket_match:
        try:
            return json.loads(bracket_match.group(0))
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError("No valid JSON found in LLM response", text, 0)


#: Models that reject a non-default sampling temperature. Anthropic's current
#: generation (Sonnet 5.5 and siblings) refuses temperature, top_p and top_k;
#: API version 2026-10-21 rejects the fields outright. Sending them is a hard
#: error, not a warning, so the client must not send them at all.
_TEMPERATURE_REJECTING = ("claude-sonnet-5", "claude-opus-5", "claude-fable-5",
                          "claude-haiku-5")


def rejects_temperature(model: str) -> bool:
    """True when this model must not be sent a sampling temperature."""
    name = (model or "").lower()
    return any(name.startswith(prefix) for prefix in _TEMPERATURE_REJECTING)


def _is_refusal(stop_reason: object) -> bool:
    return isinstance(stop_reason, str) and stop_reason.lower() == "refusal"


class AnthropicClient:
    """LLM client using Anthropic's Claude API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        """Initialize the Anthropic client.

        Args:
            api_key: Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.
            model: Model identifier to use.
        """
        import anthropic

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model
        self.client = anthropic.Anthropic(api_key=self.api_key)
        #: Set by generate(): the model that actually answered, which a
        #: server-side fallback may not make the same as self.model.
        self.last_response_model: str = model
        logger.info("Initialized AnthropicClient with model=%s", self.model)

    @retry_api_call()
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> str:
        """Generate text using Claude."""
        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if not rejects_temperature(self.model):
            kwargs["temperature"] = temperature
        if system_prompt:
            kwargs["system"] = system_prompt

        logger.debug(
            "Anthropic API call: model=%s, max_tokens=%d, temp=%.1f, prompt_len=%d",
            self.model,
            max_tokens,
            temperature,
            len(prompt),
        )

        response = self.client.messages.create(**kwargs)
        text = "".join(
            getattr(block, "text", "") or ""
            for block in getattr(response, "content", []) or []
            if getattr(block, "type", None) == "text"
        )
        stop_reason = getattr(response, "stop_reason", None)
        # Server-side fallbacks can answer with a different model. Record it: a
        # review produced by a model other than the configured one must not be
        # priced, or attributed, as the configured one.
        answered_by = getattr(response, "model", None) or self.model
        self.last_response_model = answered_by
        if answered_by != self.model:
            logger.warning(
                "Anthropic answered with model %r instead of the requested %r; "
                "exclude this result from any model-specific calibration.",
                answered_by,
                self.model,
            )
        if _is_refusal(stop_reason):
            logger.error(
                "Anthropic refused the request (stop_reason='refusal', model=%s); "
                "returning empty text so the caller cannot treat it as a review.",
                answered_by,
            )
            _meter(response, answered_by, "anthropic")
            return ""
        _guard_response(text, stop_reason, self.model, max_tokens, "Anthropic")
        _meter(response, answered_by, "anthropic")
        logger.debug("Anthropic response: %d chars from %s", len(text), answered_by)
        return text

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict:
        """Generate structured JSON using Claude."""
        json_system = system_prompt
        if "json" not in system_prompt.lower():
            json_system = (system_prompt + "\n\nRespond ONLY with valid JSON.").strip()

        text = self.generate(prompt, json_system, max_tokens, temperature)

        try:
            return _extract_json(text)
        except json.JSONDecodeError:
            logger.warning("JSON parse failed, retrying with stricter instructions")
            strict_prompt = (
                prompt + "\n\nIMPORTANT: Respond with ONLY a valid JSON object. "
                "No explanation, no markdown, no code fences. Just the JSON."
            )
            text = self.generate(strict_prompt, json_system, max_tokens, temperature)
            return _extract_json(text)


class MiniMaxClient:
    """LLM client using MiniMax via the Anthropic-compatible API."""

    MINIMAX_BASE_URL = "https://api.minimax.io/anthropic"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "MiniMax-M2.7",
        base_url: Optional[str] = None,
    ):
        """Initialize the MiniMax client.

        Args:
            api_key: MiniMax API key. Falls back to MINIMAX_API_KEY env var.
            model: Model identifier (e.g. MiniMax-M2.7, MiniMax-M2.5).
            base_url: Override base URL for the Anthropic-compatible endpoint.
        """
        import anthropic

        self.api_key = api_key or os.environ.get("MINIMAX_API_KEY", "")
        self.model = model
        self.client = anthropic.Anthropic(
            api_key=self.api_key,
            base_url=base_url or self.MINIMAX_BASE_URL,
        )
        logger.info("Initialized MiniMaxClient with model=%s", self.model)

    @retry_api_call()
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> str:
        """Generate text using MiniMax."""
        # MiniMax temperature range is (0.0, 1.0]
        temperature = max(0.01, min(1.0, temperature))

        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        logger.debug(
            "MiniMax API call: model=%s, max_tokens=%d, temp=%.2f, prompt_len=%d",
            self.model,
            max_tokens,
            temperature,
            len(prompt),
        )

        response = self.client.messages.create(**kwargs)
        # MiniMax may return thinking blocks; extract only text blocks
        text_parts = [block.text for block in response.content if block.type == "text"]
        text = "\n".join(text_parts)
        _guard_response(text, getattr(response, "stop_reason", None),
                        self.model, max_tokens, "MiniMax")
        _meter(response, self.model, "minimax")
        logger.debug("MiniMax response: %d chars", len(text))
        return text

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict:
        """Generate structured JSON using MiniMax."""
        json_system = system_prompt
        if "json" not in system_prompt.lower():
            json_system = (system_prompt + "\n\nRespond ONLY with valid JSON.").strip()

        text = self.generate(prompt, json_system, max_tokens, temperature)

        try:
            return _extract_json(text)
        except json.JSONDecodeError:
            logger.warning("JSON parse failed, retrying with stricter instructions")
            strict_prompt = (
                prompt + "\n\nIMPORTANT: Respond with ONLY a valid JSON object. "
                "No explanation, no markdown, no code fences. Just the JSON."
            )
            text = self.generate(strict_prompt, json_system, max_tokens, temperature)
            return _extract_json(text)


class OpenAIClient:
    """LLM client using OpenAI's API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
    ):
        """Initialize the OpenAI(-compatible) client.

        Args:
            api_key: API key. Falls back to the ``api_key_env`` env var.
            model: Model identifier to use.
            base_url: Optional OpenAI-compatible endpoint (e.g. DeepSeek's
                https://api.deepseek.com).
            api_key_env: Env var to read the key from (DEEPSEEK_API_KEY for
                the deepseek provider).
        """
        import openai

        self.api_key = api_key or os.environ.get(api_key_env, "")
        if not self.api_key:
            # Say which variable is empty. Handed an empty key, the
            # provider answers with an authentication error, and that
            # reads as a revoked key or an outage -- DeepSeek's phrasing
            # is "Authentication Fails (governor)", which even looks like
            # a rate limit. The real cause is usually an unfound .env.
            raise ValueError(
                f"{api_key_env} is not set, so every call would fail as an "
                "authentication error. Put it in .env at the project root "
                "(or beside the config passed to --config), or export it."
            )
        self.model = model
        kwargs = {"api_key": self.api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**kwargs)
        logger.info(
            "Initialized OpenAIClient with model=%s base_url=%s",
            self.model, base_url or "default",
        )

    @retry_api_call()
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> str:
        """Generate text using OpenAI."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        logger.debug(
            "OpenAI API call: model=%s, max_tokens=%d, temp=%.1f, prompt_len=%d",
            self.model,
            max_tokens,
            temperature,
            len(prompt),
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choice = response.choices[0]
        # J1: `content or ""` used to swallow BOTH an empty response and
        # a truncated one, with finish_reason never inspected.
        finish = getattr(choice, "finish_reason", None)
        text = choice.message.content or ""
        _guard_response(text, finish, self.model, max_tokens, "OpenAI-compatible")
        _meter(response, self.model, "openai-compatible")
        logger.debug("OpenAI response: %d chars (finish=%s)", len(text), finish)
        return text

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict:
        """Generate structured JSON using OpenAI."""
        json_system = system_prompt
        if "json" not in system_prompt.lower():
            json_system = (system_prompt + "\n\nRespond ONLY with valid JSON.").strip()

        text = self.generate(prompt, json_system, max_tokens, temperature)

        try:
            return _extract_json(text)
        except json.JSONDecodeError:
            logger.warning("JSON parse failed, retrying with stricter instructions")
            strict_prompt = (
                prompt + "\n\nIMPORTANT: Respond with ONLY a valid JSON object. "
                "No explanation, no markdown, no code fences. Just the JSON."
            )
            text = self.generate(strict_prompt, json_system, max_tokens, temperature)
            return _extract_json(text)


# Calibration pin (2026-07-11): every anchored threshold in
# calibration/anchors_edm.yaml (EDM P25 6.3, JEDM 5.15, JLA 5.4) was
# computed from reviews GENERATED and SCORED by this model. Routing the
# 'review' or 'scoring' stage to a different model silently invalidates
# those thresholds — all anchor corpora must be re-reviewed to
# recalibrate. Stages 1-3 (ingestion, venue classification, related
# work) only assemble review INPUTS and may be tiered freely.
CALIBRATION_PINNED_MODEL = "deepseek-v4-pro"
CALIBRATION_PINNED_STAGES = ("review", "scoring")


def check_calibration_pin(stage: Optional[str], model: str) -> None:
    """Warn when a calibration-pinned stage is routed off the pinned model."""
    if (
        stage in CALIBRATION_PINNED_STAGES
        and model
        and model != CALIBRATION_PINNED_MODEL
    ):
        logger.warning(
            "Stage %r is routed to model %r but the anchored calibration "
            "thresholds were computed with %r. Calibrated verdicts are "
            "INVALID until the anchor corpora are re-reviewed with the "
            "new model.",
            stage,
            model,
            CALIBRATION_PINNED_MODEL,
        )


def resolve_stage_model(config: dict, stage: Optional[str] = None) -> str:
    """Resolve the model for a pipeline stage from config.

    Resolution: ``llm.stage_models[<stage>]`` if present, else the
    global ``llm.model``. Returns "" when neither is set (provider
    defaults apply downstream in :func:`create_llm_client`).
    """
    llm_config = config.get("llm", {}) or {}
    if stage:
        stage_models = llm_config.get("stage_models", {}) or {}
        override = stage_models.get(stage)
        if override:
            return str(override)
    return str(llm_config.get("model", "") or "")


def resolve_stage_provider(config: dict, stage: Optional[str] = None) -> str:
    """Resolve the provider for a pipeline stage.

    Resolution: llm.stage_providers[<stage>] if present, else llm.provider.

    This exists so the reviewer can run on one family while the cheap stages
    that assemble its inputs stay on another -- the reviewer-independence
    change in docs/sonnet_reviewer_change.md. Per-stage MODEL overrides
    already existed; per-stage PROVIDER did not, which meant switching the
    review stage to Claude switched ingestion and search too.
    """
    llm_config = config.get("llm", {}) or {}
    if stage:
        stage_providers = llm_config.get("stage_providers", {}) or {}
        override = stage_providers.get(stage)
        if override:
            return str(override)
    return str(llm_config.get("provider", "anthropic"))


def create_llm_client(config: dict, stage: Optional[str] = None) -> LLMClient:
    """Factory function to create an LLM client from config.

    Args:
        config: Configuration dictionary with 'llm' section containing
            'provider' and 'model' keys, and optionally 'stage_models'
            mapping pipeline stage names (ingestion,
            venue_classification, related_work, review, scoring) to
            per-stage model overrides for cost tiering.
        stage: Optional pipeline stage name. When given, the model is
            resolved via :func:`resolve_stage_model` so reasoning-light
            stages can run on a cheaper model (e.g. deepseek-v4-flash)
            while the review/scoring stages keep the calibration-pinned
            model.

    Returns:
        An LLM client instance.

    Raises:
        ValueError: If the provider is not supported.
    """
    llm_config = config.get("llm", {})
    provider = resolve_stage_provider(config, stage)
    model = resolve_stage_model(config, stage)
    check_calibration_pin(stage, model)

    if provider == "anthropic":
        model = model or "claude-sonnet-4-20250514"
        return AnthropicClient(model=model)
    elif provider == "openai":
        model = model or "gpt-4o"
        return OpenAIClient(model=model)
    elif provider == "minimax":
        model = model or "MiniMax-M2.7"
        base_url = llm_config.get("base_url")
        return MiniMaxClient(model=model, base_url=base_url)
    elif provider == "deepseek":
        # DeepSeek is OpenAI-compatible; reuse OpenAIClient with the
        # DeepSeek endpoint + key (2026-07-03: MiniMax retired).
        model = model or "deepseek-v4-pro"
        base_url = llm_config.get("base_url") or "https://api.deepseek.com"
        return OpenAIClient(
            model=model, base_url=base_url, api_key_env="DEEPSEEK_API_KEY"
        )
    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. Use 'anthropic', "
            f"'openai', 'minimax', or 'deepseek'."
        )
