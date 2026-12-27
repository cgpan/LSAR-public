"""Judge Panel LLM Router for QMAR v2.0.0.

Defaults 100% to `$0.00` subscription Claude Code CLI (`CLAUDE_BACKEND=cli`,
`claude-sonnet-5-6` primary judge, `claude-haiku-5-5` auxiliary triage), while
providing a clean opt-in multi-provider adapter (`--panel cross-family`) for
orthogonal secondary model families (`deepseek`, `openai`, `gemini`) when
explicitly requested by the user.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from qmar.claude_cli_backend import (
    CLAUDE_HAIKU_5_5,
    CLAUDE_SONNET_5_6,
    ClaudeCallMetadata,
    ClaudeMalformedResponseError,
    call_claude_detailed,
    extract_inner_json,
    resolve_claude_backend,
)


@dataclass(frozen=True)
class JudgeSpec:
    """Specification of one judge model in the QMAR referee panel."""

    provider: LiteralProvider
    model: str
    effort: str | None = "low"


LiteralProvider = str  # "claude-cli" | "anthropic-api" | "deepseek" | "openai" | "gemini"


@dataclass
class JudgeCallRecord:
    """Unified billing and token ledger row across all panel providers."""

    provider: str
    model: str
    actual_model: str
    stage: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    billing_mode: str
    billed_cost_usd: float
    estimated_api_equivalent_cost_usd: float
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "actual_model": self.actual_model,
            "stage": self.stage,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "billing_mode": self.billing_mode,
            "billed_cost_usd": round(float(self.billed_cost_usd), 6),
            "estimated_api_equivalent_cost_usd": round(
                float(self.estimated_api_equivalent_cost_usd), 6
            ),
            "duration_sec": round(float(self.duration_sec), 4),
        }


class JudgePanelClient:
    """Executes single-family (`$0.00` Claude CLI) or opt-in cross-family referee calls."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.config = dict(config or {})
        self.environ = environ
        self.log_path = log_path
        self._ledger: list[JudgeCallRecord] = []

    def reset_ledger(self) -> None:
        self._ledger.clear()

    def drain_ledger(self) -> list[dict[str, Any]]:
        rows = [r.to_dict() for r in self._ledger]
        self._ledger.clear()
        return rows

    def billing_summary(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_calls": len(rows),
            "input_tokens": sum(int(r.get("input_tokens", 0)) for r in rows),
            "output_tokens": sum(int(r.get("output_tokens", 0)) for r in rows),
            "cache_read_input_tokens": sum(int(r.get("cache_read_input_tokens", 0)) for r in rows),
            "billed_cost_usd": round(sum(float(r.get("billed_cost_usd", 0.0)) for r in rows), 6),
            "estimated_api_equivalent_cost_usd": round(
                sum(float(r.get("estimated_api_equivalent_cost_usd", 0.0)) for r in rows),
                6,
            ),
            "models_used": sorted({f"{r['provider']}/{r['actual_model']}" for r in rows}),
            "calls": rows,
        }

    def resolve_panel_specs(
        self,
        n_draws: int = 3,
        *,
        panel_mode: str | None = None,
        n_initial: int | None = None,
    ) -> list[JudgeSpec]:
        """Return ordered `JudgeSpec` sequence for `n_draws` sequential referee personas.

        `n_draws` includes the optional escalation draws. `n_initial` is the number of draws that
        always run; the cross-family judge takes the last of those, so it is used in every review.
        """
        panel_cfg = self.config.get("panel") or {}
        mode = (panel_mode or panel_cfg.get("mode") or "claude_cli").strip().lower()
        primary_model = str(panel_cfg.get("primary_model") or CLAUDE_SONNET_5_6).strip()
        primary_effort = str(panel_cfg.get("effort") or "low").strip()
        claude_backend = resolve_claude_backend(self.config, environ=self.environ)
        primary_provider = "claude-cli" if claude_backend == "cli" else "anthropic-api"

        specs = [
            JudgeSpec(provider=primary_provider, model=primary_model, effort=primary_effort)
            for _ in range(max(1, n_draws))
        ]
        if mode == "cross-family" or mode == "cross_family":
            sec_provider = str(panel_cfg.get("secondary_provider") or "deepseek").strip().lower()
            sec_model = str(
                panel_cfg.get("secondary_model")
                or ("deepseek-chat" if sec_provider == "deepseek" else "gemini-2.5-pro")
            ).strip()
            # The last draw that always runs goes to the secondary model family. Assigning it to
            # the last *possible* draw would leave it unused unless a review escalates to k_max.
            n_always = min(len(specs), max(1, n_initial if n_initial is not None else len(specs)))
            if n_always >= 2:
                specs[n_always - 1] = JudgeSpec(
                    provider=sec_provider, model=sec_model, effort=None
                )
        return specs

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str,
        spec: JudgeSpec | None = None,
        stage: str = "referee_review",
        json_schema: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single structured JSON call on `spec` and record ledger metrics."""
        active_spec = spec or JudgeSpec(
            provider="claude-cli", model=CLAUDE_SONNET_5_6, effort="low"
        )
        prov = active_spec.provider.lower()
        if prov in {"claude-cli", "anthropic-api", "anthropic", "cli", "api"}:
            backend = "api" if prov in {"anthropic-api", "api"} else "cli"
            last_json_err: Exception | None = None
            for attempt in range(2):
                eff_prompt = (
                    prompt
                    if attempt == 0
                    else (
                        f"{prompt}\n\nCRITICAL: Your previous output had a JSON syntax error. "
                        "Output ONLY a strictly valid RFC 8259 JSON object with double-quoted keys "
                        "and escaped internal quotes, with zero markdown fences or commentary."
                    )
                )
                try:
                    res = call_claude_detailed(
                        eff_prompt,
                        model=active_spec.model,
                        system_prompt=system_prompt,
                        backend=backend,
                        config=self.config,
                        effort=active_spec.effort,
                        json_schema=json_schema,
                        expect_json=True,
                        stage=stage,
                        independent_replication=True,
                        log_path=self.log_path,
                        environ=self.environ,
                    )
                    self._record_claude_meta(
                        res.metadata, provider_label=f"claude-{backend}", stage=stage
                    )
                    if isinstance(res.structured_output, dict):
                        return res.structured_output
                    parsed = extract_inner_json(res.text)
                    if not isinstance(parsed, dict):
                        raise ClaudeMalformedResponseError(
                            f"Expected JSON object from {active_spec.model}, got {type(parsed)}"
                        )
                    return parsed
                except ClaudeMalformedResponseError as exc:
                    last_json_err = exc
                    if attempt == 1:
                        raise
            assert last_json_err is not None
            raise last_json_err

        if prov in {"deepseek", "openai"}:
            return self._call_openai_compatible_json(
                prompt=prompt,
                system_prompt=system_prompt,
                provider=prov,
                model=active_spec.model,
                stage=stage,
            )

        if prov == "gemini":
            return self._call_gemini_rest_json(
                prompt=prompt,
                system_prompt=system_prompt,
                model=active_spec.model,
                stage=stage,
            )

        raise ValueError(
            f"Unsupported judge provider {active_spec.provider!r}; expected 'claude-cli', "
            "'anthropic-api', 'deepseek', 'openai', or 'gemini'."
        )

    def classify_fast_json(
        self,
        prompt: str,
        *,
        system_prompt: str,
        stage: str = "fast_triage",
    ) -> dict[str, Any]:
        """Optional fast auxiliary classification using exact `claude-haiku-5-5`."""
        claude_backend = resolve_claude_backend(self.config, environ=self.environ)
        prov = "claude-cli" if claude_backend == "cli" else "anthropic-api"
        return self.generate_json(
            prompt,
            system_prompt=system_prompt,
            spec=JudgeSpec(provider=prov, model=CLAUDE_HAIKU_5_5, effort="low"),
            stage=stage,
        )

    def _record_claude_meta(
        self, meta: ClaudeCallMetadata, *, provider_label: str, stage: str
    ) -> None:
        self._ledger.append(
            JudgeCallRecord(
                provider=provider_label,
                model=meta.requested_model,
                actual_model=meta.actual_model or meta.requested_model,
                stage=stage,
                input_tokens=meta.input_tokens,
                output_tokens=meta.output_tokens,
                cache_read_input_tokens=meta.cache_read_input_tokens,
                cache_creation_input_tokens=meta.cache_creation_input_tokens,
                billing_mode=meta.billing_mode,
                billed_cost_usd=meta.billed_cost_usd,
                estimated_api_equivalent_cost_usd=meta.estimated_api_equivalent_cost_usd,
                duration_sec=meta.duration_sec,
            )
        )

    def _call_openai_compatible_json(
        self,
        *,
        prompt: str,
        system_prompt: str,
        provider: str,
        model: str,
        stage: str,
    ) -> dict[str, Any]:
        import openai

        env = os.environ if self.environ is None else self.environ
        if provider == "deepseek":
            api_key = (env.get("DEEPSEEK_API_KEY") or "").strip()
            base_url = (env.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is required for cross-family DeepSeek judge.")
        else:
            api_key = (env.get("OPENAI_API_KEY") or "").strip()
            base_url = (env.get("OPENAI_BASE_URL") or "").strip() or None  # type: ignore[assignment]
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required for cross-family OpenAI judge.")

        t0 = time.monotonic()
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        sys_msg = (
            system_prompt
            if "json" in system_prompt.lower()
            else f"{system_prompt}\n\nRespond ONLY with a valid JSON object."
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            max_tokens=8192,
            temperature=0.2,
        )
        dur = time.monotonic() - t0
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        est_usd = round((in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0, 6)
        self._ledger.append(
            JudgeCallRecord(
                provider=provider,
                model=model,
                actual_model=str(getattr(resp, "model", None) or model),
                stage=stage,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                billing_mode="paid_api",
                billed_cost_usd=est_usd,
                estimated_api_equivalent_cost_usd=est_usd,
                duration_sec=dur,
            )
        )
        parsed = extract_inner_json(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON dict from {provider}/{model}.")
        return parsed

    def _call_gemini_rest_json(
        self,
        *,
        prompt: str,
        system_prompt: str,
        model: str,
        stage: str,
    ) -> dict[str, Any]:
        env = os.environ if self.environ is None else self.environ
        api_key = (env.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for cross-family Gemini judge.")
        t0 = time.monotonic()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        }
        resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=180.0)
        resp.raise_for_status()
        data = resp.json()
        dur = time.monotonic() - t0
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "".join(str(p.get("text") or "") for p in parts)
        u = data.get("usageMetadata") or {}
        in_tok = int(u.get("promptTokenCount") or 0)
        out_tok = int(u.get("candidatesTokenCount") or 0)
        est_usd = round((in_tok * 1.25 + out_tok * 10.0) / 1_000_000.0, 6)
        self._ledger.append(
            JudgeCallRecord(
                provider="gemini",
                model=model,
                actual_model=model,
                stage=stage,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                billing_mode="paid_api",
                billed_cost_usd=est_usd,
                estimated_api_equivalent_cost_usd=est_usd,
                duration_sec=dur,
            )
        )
        parsed = extract_inner_json(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON dict from gemini/{model}.")
        return parsed
