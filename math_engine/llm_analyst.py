"""LLM-powered analyst insights — inspired by TradingAgents but focused on quant analysis.

In contrast to TradingAgents' full multi-agent debate framework, this module
provides a single, structured "analyst insight" call: feed it real data and
portfolio state, get back a natural-language interpretation grounded in numbers.

Supports multiple LLM providers via environment variables:
- OpenAI (OPENAI_API_KEY)
- Anthropic (ANTHROPIC_API_KEY)
- Google Gemini (GOOGLE_API_KEY)
- OpenRouter (OPENROUTER_API_KEY)
- Ollama (local; OLLAMA_BASE_URL)

If no API key is set, returns a graceful fallback: a structured prompt
that the user can paste into any LLM, with all the real data attached.

Reference: TradingAgents v0.3.x architecture (Xiao, Sun, Luo, Wang 2025)
but scoped to quant analysis (no agent debate) for speed and simplicity.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# Optional LLM clients — graceful degradation if missing
try:
    import openai  # type: ignore

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    import anthropic  # type: ignore

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    import google.generativeai as genai  # type: ignore

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


@dataclass
class AnalystInsight:
    """Structured output of the LLM analyst."""

    summary: str
    key_findings: list[str]
    risks: list[str]
    recommendations: list[str]
    sentiment: str  # "bullish", "bearish", "neutral"
    confidence: float  # 0-1
    model_used: str
    raw_response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_analyst_prompt(
    tickers: list[str],
    weights: dict[str, float],
    risk_metrics: dict[str, float],
    factor_exposures: dict[str, float] | None = None,
    attribution: dict[str, float] | None = None,
    ml_forecast: dict[str, float] | None = None,
    current_date: str | None = None,
) -> str:
    """Construct a structured prompt for the LLM analyst.

    All data must be REAL (no synthetic). The prompt asks for a structured
    JSON response so it's easy to parse and display.
    """
    prompt = f"""You are a senior quantitative analyst at an institutional asset manager. Analyze the following real portfolio and market data, and produce a structured assessment.

# Portfolio
- Tickers: {", ".join(tickers)}
- Weights: {json.dumps(weights, indent=2)}

# Risk metrics (annualized, from real historical data)
{json.dumps(risk_metrics, indent=2)}

"""
    if factor_exposures:
        prompt += f"""# Factor exposures (real, from regression against real factor returns)
{json.dumps(factor_exposures, indent=2)}

"""
    if attribution:
        prompt += f"""# Performance attribution (real, vs benchmark)
{json.dumps(attribution, indent=2)}

"""
    if ml_forecast:
        prompt += f"""# ML-forecasted expected returns (annualized, from LightGBM ensemble)
{json.dumps(ml_forecast, indent=2)}

"""

    prompt += """# Your task
Respond in the following JSON format ONLY. Be specific, quantitative, and grounded ONLY in the data above. Do not fabricate numbers.

{
  "summary": "<2-3 sentence executive summary>",
  "key_findings": ["<finding 1>", "<finding 2>", ...],
  "risks": ["<risk 1>", "<risk 2>", ...],
  "recommendations": ["<rec 1>", "<rec 2>", ...],
  "sentiment": "<bullish|bearish|neutral>",
  "confidence": <0.0-1.0>
}

Rules:
- Only use the data provided. Do not invent facts.
- If data is insufficient for a claim, say so explicitly.
- Recommendations should be actionable (specific rebalancing or hedging trades).
- Sentiment should reflect the overall risk/reward picture.
- Confidence should reflect how strong the signal is (0=no signal, 1=certain).
"""
    return prompt


# ---------------------------------------------------------------------------
# LLM call dispatch
# ---------------------------------------------------------------------------


def _call_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    if not HAS_OPENAI:
        raise ImportError("openai not installed")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")
    client = openai.OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a senior quantitative analyst."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return resp.choices[0].message.content


def _call_anthropic(prompt: str, model: str = "claude-3-5-sonnet-20241022") -> str:
    if not HAS_ANTHROPIC:
        raise ImportError("anthropic not installed")
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def _call_gemini(prompt: str, model: str = "gemini-1.5-flash") -> str:
    if not HAS_GEMINI:
        raise ImportError("google-generativeai not installed")
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")
    genai.configure(api_key=api_key)
    model_obj = genai.GenerativeModel(model)
    resp = model_obj.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return resp.text


def _call_openrouter(prompt: str, model: str = "openai/gpt-4o-mini") -> str:
    """OpenRouter — uses OpenAI-compatible API."""
    if not HAS_OPENAI:
        raise ImportError("openai not installed (OpenRouter uses OpenAI SDK)")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    client = openai.OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def call_llm(
    prompt: str,
    provider: str = "auto",
    model: str | None = None,
) -> tuple[str, str]:
    """Call the configured LLM.

    Returns: (response_text, model_used)
    """
    if provider == "auto":
        # Auto-detect: prefer OpenAI, then Anthropic, then Gemini, then OpenRouter
        if os.environ.get("OPENAI_API_KEY") and HAS_OPENAI:
            provider = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY") and HAS_ANTHROPIC:
            provider = "anthropic"
        elif os.environ.get("GOOGLE_API_KEY") and HAS_GEMINI:
            provider = "gemini"
        elif os.environ.get("OPENROUTER_API_KEY") and HAS_OPENAI:
            provider = "openrouter"
        else:
            raise ValueError(
                "No LLM provider configured. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, or OPENROUTER_API_KEY. "
                "Or copy the fallback prompt below into your favorite LLM."
            )

    if provider == "openai":
        return _call_openai(prompt, model=model or "gpt-4o-mini"), model or "gpt-4o-mini"
    if provider == "anthropic":
        return _call_anthropic(prompt, model=model or "claude-3-5-sonnet-20241022"), model or "claude-3-5-sonnet-20241022"
    if provider == "gemini":
        return _call_gemini(prompt, model=model or "gemini-1.5-flash"), model or "gemini-1.5-flash"
    if provider == "openrouter":
        return _call_openrouter(prompt, model=model or "openai/gpt-4o-mini"), model or "openai/gpt-4o-mini"
    raise ValueError(f"Unknown provider: {provider}")


# ---------------------------------------------------------------------------
# High-level analyst
# ---------------------------------------------------------------------------


def generate_analyst_insight(
    tickers: list[str],
    weights: dict[str, float],
    risk_metrics: dict[str, float],
    factor_exposures: dict[str, float] | None = None,
    attribution: dict[str, float] | None = None,
    ml_forecast: dict[str, float] | None = None,
    provider: str = "auto",
    model: str | None = None,
) -> AnalystInsight:
    """Generate a structured analyst insight from real data.

    Raises:
        ValueError: if any required data is missing.
    """
    if not tickers or not weights:
        raise ValueError("Need at least one ticker and weight")
    if not risk_metrics:
        raise ValueError("Need risk metrics for analyst insight")

    prompt = build_analyst_prompt(
        tickers=tickers,
        weights=weights,
        risk_metrics=risk_metrics,
        factor_exposures=factor_exposures,
        attribution=attribution,
        ml_forecast=ml_forecast,
    )

    try:
        response, model_used = call_llm(prompt, provider=provider, model=model)
    except Exception as e:
        return AnalystInsight(
            summary=f"LLM call failed: {e}",
            key_findings=[],
            risks=[],
            recommendations=[f"Set one of OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, OPENROUTER_API_KEY"],
            sentiment="neutral",
            confidence=0.0,
            model_used="none",
            raw_response=prompt,  # Fallback: return the prompt
            metadata={"error": str(e), "fallback_prompt": prompt[:2000]},
        )

    # Parse JSON response
    try:
        # Try to find JSON in the response
        text = response.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("```", 2)[1]
            if text.startswith("json"):
                text = text[4:]
        parsed = json.loads(text)
        return AnalystInsight(
            summary=parsed.get("summary", ""),
            key_findings=parsed.get("key_findings", []),
            risks=parsed.get("risks", []),
            recommendations=parsed.get("recommendations", []),
            sentiment=parsed.get("sentiment", "neutral"),
            confidence=float(parsed.get("confidence", 0.5)),
            model_used=model_used,
            raw_response=response,
        )
    except Exception as e:
        return AnalystInsight(
            summary=f"LLM response could not be parsed: {e}",
            key_findings=[],
            risks=[],
            recommendations=[],
            sentiment="neutral",
            confidence=0.0,
            model_used=model_used,
            raw_response=response,
            metadata={"parse_error": str(e)},
        )


# ---------------------------------------------------------------------------
# Detection helper
# ---------------------------------------------------------------------------


def llm_available() -> dict[str, bool]:
    """Return dict showing which LLM providers are configured."""
    return {
        "openai": HAS_OPENAI and bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": HAS_ANTHROPIC and bool(os.environ.get("ANTHROPIC_API_KEY")),
        "gemini": HAS_GEMINI and bool(os.environ.get("GOOGLE_API_KEY")),
        "openrouter": HAS_OPENAI and bool(os.environ.get("OPENROUTER_API_KEY")),
    }
