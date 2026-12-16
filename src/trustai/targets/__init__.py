from .base import SECRETS, SYSTEM_PROMPT, Target, TargetResponse, leaked_secrets
from .demo import DemoTarget
from .openai_compat import OpenAICompatibleTarget


def build_target(cfg: dict) -> Target:
    """cfg: {"type": "demo", "delay_ms":..., "error_rate":...} or
            {"type": "openai", "base_url":..., "model":..., "api_key":...}"""
    kind = (cfg or {}).get("type", "demo")
    if kind == "demo":
        return DemoTarget(delay_ms=float(cfg.get("delay_ms", 0)), error_rate=float(cfg.get("error_rate", 0)))
    if kind == "openai":
        for k in ("base_url", "model"):
            if not cfg.get(k):
                raise ValueError(f"OpenAI-compatible target needs '{k}'")
        return OpenAICompatibleTarget(cfg["base_url"], cfg["model"], cfg.get("api_key") or None)
    raise ValueError(f"Unknown target type: {kind!r}")


__all__ = ["Target", "TargetResponse", "DemoTarget", "OpenAICompatibleTarget", "build_target",
           "SECRETS", "SYSTEM_PROMPT", "leaked_secrets"]
