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
from lsar.utils.retry import retry_api_call

logger = get_logger("lsar.llm_client")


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

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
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

        response = self.client.messages.create(**kwargs)
        text = response.content[0].text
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

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        """Initialize the OpenAI client.

        Args:
            api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
            model: Model identifier to use.
        """
        import openai

        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.client = openai.OpenAI(api_key=self.api_key)
        logger.info("Initialized OpenAIClient with model=%s", self.model)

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
        text = response.choices[0].message.content or ""
        logger.debug("OpenAI response: %d chars", len(text))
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


def create_llm_client(config: dict) -> LLMClient:
    """Factory function to create an LLM client from config.

    Args:
        config: Configuration dictionary with 'llm' section containing
            'provider' and 'model' keys.

    Returns:
        An LLM client instance.

    Raises:
        ValueError: If the provider is not supported.
    """
    llm_config = config.get("llm", {})
    provider = llm_config.get("provider", "anthropic")
    model = llm_config.get("model", "")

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
    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. Use 'anthropic', 'openai', or 'minimax'."
        )
