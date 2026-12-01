"""Thin, optional LLM layer (Anthropic API).

Where the LLM earns its keep in this workflow:
  1. polish_outreach(): rewrite the deterministic draft so it reads like a person,
     WITHOUT adding facts. The facts block is passed in and the model is told to
     use only those facts; a post-check rejects any number not in the facts.
  2. extract_signals_llm(): read the ~4% of call notes the regex layer cannot
     (Hinglish, shorthand) and return the same JSON schema as signals.extract().

Everything else (cleaning, scoring, SKU choice, ranking, who to call) is
deterministic code. If ANTHROPIC_API_KEY is not set, the functions return the
deterministic version unchanged, so the pipeline always runs.
"""
from __future__ import annotations

import json
import os
import re

MODEL = os.getenv("MITIGATA_LLM_MODEL", "claude-haiku-5-5")   # small, cheap model is enough
# Price assumption in USD per million tokens (input, output). Update to the current price list.
PRICE_IN, PRICE_OUT = float(os.getenv("LLM_PRICE_IN", "1.0")), float(os.getenv("LLM_PRICE_OUT", "5.0"))
USD_INR = 84.0

_client = None
USAGE = {"calls": 0, "in_tokens": 0, "out_tokens": 0}


def enabled() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _get():
    global _client
    if _client is None:
        import anthropic                       # imported lazily: not needed in template mode
        _client = anthropic.Anthropic()
    return _client


def _call(system: str, user: str, max_tokens=900) -> str:
    r = _get().messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                               messages=[{"role": "user", "content": user}])
    USAGE["calls"] += 1
    USAGE["in_tokens"] += r.usage.input_tokens
    USAGE["out_tokens"] += r.usage.output_tokens
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


POLISH_SYSTEM = """You edit B2B sales outreach for Mitigata, an Indian cyber-resilience company.
Rewrite the draft so it sounds natural and specific. Rules:
- Use ONLY the facts in FACTS. Do not invent numbers, names, clients, dates or claims.
- Keep every number exactly as written in FACTS.
- No email. LinkedIn connection note <= 300 characters. Other LinkedIn messages <= 600 characters.
- Plain, respectful Indian business English. No hype words, no emojis.
Return JSON with the same keys as DRAFT."""


def polish_outreach(facts: dict, draft: dict) -> tuple[dict, str]:
    if not enabled():
        return draft, "template"
    try:
        out = _call(POLISH_SYSTEM, "FACTS:\n" + json.dumps(facts, default=str) + "\n\nDRAFT:\n" + json.dumps(draft))
        new = json.loads(out[out.find("{"): out.rfind("}") + 1])
        allowed = set(re.findall(r"\d+(?:\.\d+)?", json.dumps(facts, default=str) + json.dumps(draft)))
        for k, v in new.items():
            if not isinstance(v, str) or (set(re.findall(r"\d+(?:\.\d+)?", v)) - allowed):
                return draft, "template (llm output rejected: new number)"
        if len(new.get("li_connection_note", "")) > 300:
            return draft, "template (llm output rejected: too long)"
        return {**draft, **new}, f"llm:{MODEL}"
    except Exception as e:                          # never break the run on an API problem
        return draft, f"template (llm error: {type(e).__name__})"


SIGNAL_SYSTEM = """Extract sales signals from an Indian B2B call note (may be Hinglish).
Return JSON only: {"budget": one of [approved, needs_business_case, not_allocated, constrained, null],
"authority": [approver_engaged, approver_not_met, unknown, null], "timeline": [this_quarter, later, vague, null],
"objection": [price, effort, data_residency, pricing_not_discussed, null], "competitor": string or null}.
Use null when the note does not say. Do not guess."""


def extract_signals_llm(note: str) -> dict | None:
    if not enabled():
        return None
    try:
        out = _call(SIGNAL_SYSTEM, note, max_tokens=200)
        return json.loads(out[out.find("{"): out.rfind("}") + 1])
    except Exception:
        return None


def cost_estimate(n_outreach: int, n_notes: int) -> dict:
    """Tokens per item measured on our prompts (approx); cost in INR."""
    tin = n_outreach * 1500 + n_notes * 350
    tout = n_outreach * 700 + n_notes * 60
    usd = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
    return dict(model=MODEL, outreach_items=n_outreach, notes=n_notes, input_tokens=tin, output_tokens=tout,
                usd=round(usd, 3), inr=round(usd * USD_INR, 1))
