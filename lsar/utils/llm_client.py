"""Unified LLM client supporting Anthropic and OpenAI backends.

Provides a consistent interface for text generation and structured
JSON output across different LLM providers.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import re
from datetime import datetime, timezone
from typing import Iterator, Optional, Protocol, runtime_checkable

from lsar.utils.credentials import read_key
from lsar.utils.logger import get_logger
from lsar.utils.retry import (
    TruncatedResponseError,
    explain_provider_error,
    retry_api_call,
)

logger = get_logger("lsar.llm_client")

#: Stop/finish reasons that mean "the model ran out of room", across the
#: OpenAI-compatible ("length") and Anthropic-style ("max_tokens") APIs.
_TRUNCATION_REASONS = {"length", "max_tokens", "MAX_TOKENS"}

#: The most an input-stage call may ask for when it retries an empty
#: answer with more room (see OpenAIClient.empty_answer_retry).
_EMPTY_ANSWER_RETRY_CEILING = 8192

# K1: measured token usage for the current review, collected here
# because the clients are constructed deep inside the stage objects and
# have no route to the run directory. LSARPipeline drains this after
# each review and writes it next to the report. Prompt and completion
# are kept SEPARATE - they are priced differently, so a summed count
# cannot be turned into a defensible cost.
_USAGE_LOG: list = []

# The pipeline stage that is calling. A client is shared by every stage
# that resolves to the same model (LSARPipeline._stage_client), so the
# client cannot know which stage is using it; the pipeline says so with
# metering_stage() around each stage.
_CURRENT_STAGE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "lsar_metering_stage", default=""
)


@contextlib.contextmanager
def metering_stage(stage: str) -> Iterator[None]:
    """Label every LLM call made inside the block with *stage*."""
    token = _CURRENT_STAGE.set(stage)
    try:
        yield
    finally:
        _CURRENT_STAGE.reset(token)


def reset_usage_log() -> None:
    """Start a fresh measurement window (called per review)."""
    _USAGE_LOG.clear()


def drain_usage_log() -> list:
    """Return and clear everything measured since the last reset."""
    out = list(_USAGE_LOG)
    _USAGE_LOG.clear()
    return out


def _int_field(obj, *names: str) -> int:
    """The first of *names* on *obj* that holds a number, else 0."""
    for n in names:
        v = getattr(obj, n, None)
        if isinstance(v, (int, float)):
            return int(v)
    return 0


def _answer_outcome(text: str, stop_reason: object) -> str:
    """How _guard_response will judge an answer: ok, empty or truncated."""
    if not (text or "").strip():
        return "empty"
    if stop_reason in _TRUNCATION_REASONS:
        return "truncated"
    return "ok"


def _meter(
    response,
    model: str,
    provider: str,
    stage: Optional[str] = None,
    outcome: str = "ok",
) -> None:
    """Record one call's usage. Never raises into the caller.

    Each row is one call, stamped with the UTC time its answer arrived
    and the pipeline stage that made it, so a host can price calls
    whose rate depends on the time of day (DeepSeek's off-peak hours)
    and see which stage spent what.

    Clients meter BEFORE _guard_response: an answer the guard refuses
    (empty, or cut off at the token cap) was still billed, so it is
    counted, with ``outcome`` saying it was refused.
    """
    try:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        usage = getattr(response, "usage", None)
        if usage is None:
            return

        cached = _int_field(usage, "prompt_cache_hit_tokens", "cache_read_input_tokens")
        if not cached:
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached = _int_field(details, "cached_tokens")
        # Reasoning ("thinking") tokens bill as output and are already
        # inside completion_tokens; kept apart so a host can see how much
        # of a call's budget went to reasoning rather than the answer.
        reasoning = 0
        completion_details = getattr(usage, "completion_tokens_details", None)
        if completion_details is not None:
            reasoning = _int_field(completion_details, "reasoning_tokens")
        _USAGE_LOG.append({
            "timestamp": timestamp,
            "provider": provider,
            "model": model,
            "stage": stage or _CURRENT_STAGE.get(),
            "prompt_tokens": _int_field(usage, "prompt_tokens", "input_tokens"),
            "completion_tokens": _int_field(usage, "completion_tokens", "output_tokens"),
            "cached_prompt_tokens": cached,
            "reasoning_tokens": reasoning,
            "outcome": outcome,
        })
    except Exception:  # noqa: BLE001 - metering is never fatal
        pass


def _raise_if_final(exc: Exception, provider: str, model: str, key_env: str) -> None:
    """Re-raise a provider refusal that no retry can fix, explained.

    Called from inside the @retry_api_call-decorated generate(), so the
    ProviderRequestError it raises is not retried: a rejected key, an
    empty account or a retired model id fails on the first answer
    instead of after three backed-off attempts.
    """
    explained = explain_provider_error(exc, provider, model, key_env)
    if explained is not None:
        raise explained from exc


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
        err = TruncatedResponseError(
            f"empty response from {provider} model {model} "
            f"(stop_reason={stop_reason!r})"
        )
        err.empty = True
        raise err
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


class AnthropicClient:
    """LLM client using Anthropic's Claude API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        """Initialize the Anthropic client.

        Args:
            api_key: Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.
            model: Model identifier to use.
        """
        import anthropic

        self.api_key = api_key or read_key("ANTHROPIC_API_KEY")
        self.model = model
        self.client = anthropic.Anthropic(api_key=self.api_key)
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
            "temperature": temperature,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        logger.debug(
            "Anthropic API call: model=%s, max_tokens=%d, temp=%.1f, prompt_len=%d",
            self.model,
            max_tokens,
            temperature,
            len(prompt),
        )

        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:
            _raise_if_final(exc, "Anthropic", self.model, "ANTHROPIC_API_KEY")
            raise
        text = response.content[0].text
        stop = getattr(response, "stop_reason", None)
        _meter(response, self.model, "anthropic", outcome=_answer_outcome(text, stop))
        _guard_response(text, stop, self.model, max_tokens, "Anthropic")
        logger.debug("Anthropic response: %d chars", len(text))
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

        self.api_key = api_key or read_key("MINIMAX_API_KEY")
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

        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:
            _raise_if_final(exc, "MiniMax", self.model, "MINIMAX_API_KEY")
            raise
        # MiniMax may return thinking blocks; extract only text blocks
        text_parts = [block.text for block in response.content if block.type == "text"]
        text = "\n".join(text_parts)
        stop = getattr(response, "stop_reason", None)
        _meter(response, self.model, "minimax", outcome=_answer_outcome(text, stop))
        _guard_response(text, stop, self.model, max_tokens, "MiniMax")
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
        thinking: Optional[bool] = None,
        empty_answer_retry: bool = False,
    ):
        """Initialize the OpenAI(-compatible) client.

        Args:
            api_key: API key. Falls back to the ``api_key_env`` env var.
            model: Model identifier to use.
            base_url: Optional OpenAI-compatible endpoint (e.g. DeepSeek's
                https://api.deepseek.com).
            api_key_env: Env var to read the key from (DEEPSEEK_API_KEY for
                the deepseek provider).
            thinking: DeepSeek's reasoning switch. None sends nothing, so
                the provider's default applies (DeepSeek thinks by
                default); False sends ``thinking: disabled`` and True
                ``enabled``. Only DeepSeek accepts the field.
            empty_answer_retry: When an answer comes back EMPTY because
                the token cap was reached (the budget went on reasoning),
                ask once more with twice the room instead of letting the
                retry decorator repeat the same request, which fails the
                same way. For the input stages only: the review and
                scoring stages keep their retries exactly as calibrated.
        """
        import openai

        self.api_key = api_key or read_key(api_key_env)
        if not self.api_key:
            # Say which variable is empty. Handed an empty key, the
            # provider answers with an authentication error, and that
            # reads as a revoked key or an outage -- DeepSeek's phrasing
            # is "Authentication Fails (governor)", which even looks like
            # a rate limit. The real cause is usually an unfound .env.
            raise ValueError(
                f"{api_key_env} is not set (or still holds the .env.example "
                "placeholder), so every call would fail as an "
                "authentication error. Put it in .env at the project root "
                "(or beside the config passed to --config), or export it."
            )
        self.model = model
        self.api_key_env = api_key_env
        self.thinking = thinking
        self.empty_answer_retry = empty_answer_retry
        self.provider_label = "DeepSeek" if "deepseek" in (base_url or "") else "OpenAI"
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

        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.thinking is not None:
            request["extra_body"] = {
                "thinking": {"type": "enabled" if self.thinking else "disabled"}
            }
        text, finish = self._complete(request)
        if (
            self.empty_answer_retry
            and not text.strip()
            and finish in _TRUNCATION_REASONS
        ):
            # The whole budget went before the answer began (reasoning,
            # on DeepSeek). The same request would fail the same way, so
            # ask once with more room, and if that fails too, stop.
            max_tokens = min(max_tokens * 2, _EMPTY_ANSWER_RETRY_CEILING)
            logger.warning(
                "%s model %s answered nothing before its token cap "
                "(finish_reason=%r); asking once more with max_tokens=%d",
                self.provider_label, self.model, finish, max_tokens,
            )
            request["max_tokens"] = max_tokens
            text, finish = self._complete(request)
            try:
                _guard_response(text, finish, self.model, max_tokens, "OpenAI-compatible")
            except TruncatedResponseError as exc:
                exc.retry_same_request = False
                raise
        else:
            _guard_response(text, finish, self.model, max_tokens, "OpenAI-compatible")
        logger.debug("OpenAI response: %d chars (finish=%s)", len(text), finish)
        return text

    def _complete(self, request: dict) -> tuple[str, object]:
        """Send one request; meter it and return (text, finish_reason)."""
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            _raise_if_final(exc, self.provider_label, self.model, self.api_key_env)
            raise
        choice = response.choices[0]
        # J1: `content or ""` used to swallow BOTH an empty response and
        # a truncated one, with finish_reason never inspected.
        finish = getattr(choice, "finish_reason", None)
        text = choice.message.content or ""
        _meter(response, self.model, "openai-compatible",
               outcome=_answer_outcome(text, finish))
        return text, finish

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

#: The stages that only assemble the review's inputs. On DeepSeek they
#: run with thinking disabled: DeepSeek thinks by default, and its
#: reasoning is spent from the same max_tokens as the answer, so the
#: related-work summarizer's 512 tokens were often gone before it wrote
#: a word (an empty answer with finish_reason 'length'). EDM-ARS's own
#: agents have always sent the same switch. The pinned review and
#: scoring stages are deliberately left on the provider default: every
#: calibration anchor was reviewed and scored that way.
INPUT_STAGES = ("ingestion", "venue_classification", "related_work")


def is_input_stage(stage: Optional[str]) -> bool:
    """True for the stages that only assemble the review's inputs."""
    return stage in INPUT_STAGES

#: Model ids the provider has stopped serving, mapped to the id that
#: replaced them. The shipped config routed stages 1-3 to
#: `deepseek-v4-flash` for weeks after the API stopped serving it, and
#: every failure was swallowed by a stage fallback. A config copied
#: from that era -- a calibration variant, a per-experiment override --
#: still names it, so name the problem when the client is built.
RETIRED_MODEL_IDS: dict[str, str] = {"deepseek-v4-flash": "deepseek-flash"}


def check_retired_model(stage: Optional[str], model: str) -> None:
    """Warn when a stage is routed to a model the provider no longer serves."""
    replacement = RETIRED_MODEL_IDS.get(model)
    if replacement:
        logger.warning(
            "Stage %r is routed to model %r, which the provider no longer "
            "serves; every call will fail. Use %r in llm.stage_models.",
            stage or "default",
            model,
            replacement,
        )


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
            stages can run on a cheaper model (e.g. deepseek-flash)
            while the review/scoring stages keep the calibration-pinned
            model.

    Returns:
        An LLM client instance.

    Raises:
        ValueError: If the provider is not supported.
    """
    llm_config = config.get("llm", {})
    provider = llm_config.get("provider", "anthropic")
    model = resolve_stage_model(config, stage)
    check_calibration_pin(stage, model)
    check_retired_model(stage, model)

    if provider == "anthropic":
        model = model or "claude-sonnet-4-20250514"
        return AnthropicClient(model=model)
    elif provider == "openai":
        model = model or "gpt-4o"
        return OpenAIClient(model=model, empty_answer_retry=is_input_stage(stage))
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
            model=model,
            base_url=base_url,
            api_key_env="DEEPSEEK_API_KEY",
            # None and False keep the review and scoring requests and
            # retries exactly as the calibration anchors were made (see
            # INPUT_STAGES).
            thinking=False if is_input_stage(stage) else None,
            empty_answer_retry=is_input_stage(stage),
        )
    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. Use 'anthropic', "
            f"'openai', 'minimax', or 'deepseek'."
        )
