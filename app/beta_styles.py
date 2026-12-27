"""Three server-owned Beta styles, independent from auto/person/cat/dog subject mode.

Provider estimates are accounting evidence, never the customer's points price.
Real source fidelity remains unapproved; these definitions do not enable routes.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.beta_prompts import (CRAFT_RULES, CRAFT_SIZING_MODES, SUBJECT_ISOLATION_RECIPE, SUBJECT_ISOLATION_RULES,
                             mode_prompt, subject_isolation, subject_mode)
from app.errors import NonRetryableError
from app.seedream_routes import OLD_SEEDREAM_ROUTE, PRO_SEEDREAM_ROUTE, require_window, seedream_route


@dataclass(frozen=True)
class BetaStyle:
    provider: str
    model: str
    remote_model: str
    currency: str
    estimate: float


PRO_CARTOON = BetaStyle(PRO_SEEDREAM_ROUTE.provider_type, PRO_SEEDREAM_ROUTE.alias,
                        PRO_SEEDREAM_ROUTE.remote_model, "CNY", 0.30)

STYLES = {
    "cartoon": BetaStyle(OLD_SEEDREAM_ROUTE.provider_type, OLD_SEEDREAM_ROUTE.alias,
                         OLD_SEEDREAM_ROUTE.remote_model, "CNY", 0.25),
    "retro_pixel": BetaStyle("retrodiffusion", "rd-plus-retro", "rd_plus__retro", "USD", 0.06),
    "fine_pixel": BetaStyle("retrodiffusion", "rd-pro-pixelate", "rd_pro__pixelate", "USD", 0.18),
}

_SUBJECTS = {
    "auto": "subjects and objects shown in the reference, keeping their types, identity, count, pose and arrangement",
    "person": "person or people in the reference, keeping facial features, hairstyle, clothing and pose",
    "cat": "cat or cats in the reference, keeping ear shape, facial markings, fur colors, eyes and pose",
    "dog": "dog or dogs in the reference, keeping ear shape, muzzle, fur colors, eyes and pose",
}

# V1 templates remain byte-for-byte stable for queued snapshots. V2 is a
# separately versioned product template, selected only by persisted sizing mode.
_CRAFT_PROMPTS = {
    "cartoon": "Create a fresh, clean cartoon illustration of the {subject}. Use simple flat shapes. ",
    "retro_pixel": "Depict the same {subject}. Use bold, recognizable silhouettes and broad color clusters. ",
    "fine_pixel": "Convert the same {subject}. Use precise, clean contours while simplifying interiors into large coherent regions. ",
}


def prompt_version(message):
    if subject_isolation(message):
        return "CRAFT_SUBJECT_PROMPT_V3"
    if message.patternSizingMode in CRAFT_SIZING_MODES:
        return "CRAFT_PROMPT_V2"
    return "BETA_STYLE_PROMPT_V1" if message.styleKey is not None else "BETA_MODE_PROMPT_V1"


_PROMPTS = {
    "cartoon": "Create a fresh, clean cartoon illustration of the {subject}. Preserve the number of subjects, composition and identifying features. Keep the background simple. Do not add text or unrelated subjects.",
    # Retro's prompt_style supplies rendering style. Official guidance asks the
    # prompt to describe the subject, not repeat 'pixel art' styling instructions.
    "retro_pixel": "Depict the same {subject}. Keep their recognizable silhouette and main color regions, their placement and the scene composition. Do not add text, extra characters or unrelated objects.",
    "fine_pixel": "Faithfully convert the same {subject}. Preserve the precise subject count, proportions, composition, distinctive small markings and accessories of the reference. Do not invent or replace subjects, background objects or text.",
}


def style_for_key(style_key):
    if not isinstance(style_key, str) or style_key not in STYLES:
        raise NonRetryableError("ROUTE_MISMATCH")
    return STYLES[style_key]


def validate_style_route(message, model, provider, *, local_mock=False):
    """Gate new style requests; preserve the existing no-style single route."""
    if message.generationRecipeVersion is not None:
        if (message.generationRecipeVersion != SUBJECT_ISOLATION_RECIPE
                or message.patternSizingMode not in CRAFT_SIZING_MODES or message.styleKey not in STYLES):
            raise NonRetryableError("ROUTE_MISMATCH")
    if provider.type == "seedream":
        route = seedream_route(model.key)
        if (message.modelKey != model.key or model.req_key != route.remote_model
                or provider.name != model.provider or message.providerKey != provider.name):
            raise NonRetryableError("ROUTE_MISMATCH")
        require_window(route, model.extra)
    if message.styleKey is None:
        if model.key in {"rd-plus-retro", PRO_SEEDREAM_ROUTE.alias}:
            raise NonRetryableError("ROUTE_MISMATCH")
        return
    style = style_for_key(message.styleKey)
    if message.styleKey == "cartoon" and model.key == PRO_SEEDREAM_ROUTE.alias:
        style = PRO_CARTOON
    if subject_mode(message) not in _SUBJECTS:
        raise NonRetryableError("ROUTE_MISMATCH")
    if any(str(value or "").strip() for value in (message.userPrompt, message.promptTemplate, message.negativePromptTemplate)):
        raise NonRetryableError("ROUTE_MISMATCH")
    if local_mock and provider.type == "mock" and model.key == "mock-image-beta" and model.provider == provider.name:
        return
    if (provider.type != style.provider or model.key != style.model
            or model.provider != provider.name or model.req_key != style.remote_model
            or model.extra.get("remote_model", style.remote_model) != style.remote_model):
        raise NonRetryableError("ROUTE_MISMATCH")
    flag = model.extra.get("style_enabled", False)
    if flag is not True and not (isinstance(flag, str) and flag.strip().lower() == "true"):
        raise NonRetryableError("PROVIDER_DISABLED")


def style_prompt(message):
    mode = subject_mode(message)
    if message.styleKey is None:
        return mode_prompt(mode, message.patternSizingMode)
    style_for_key(message.styleKey)
    if mode not in _SUBJECTS:
        raise NonRetryableError("ROUTE_MISMATCH")
    if subject_isolation(message):
        subject = {"auto": "main foreground subjects and their important foreground props",
                   "person": "foreground person or people", "cat": "foreground cat or cats",
                   "dog": "foreground dog or dogs"}[mode]
        return _CRAFT_PROMPTS[message.styleKey].format(subject=subject) + SUBJECT_ISOLATION_RULES
    if message.patternSizingMode in CRAFT_SIZING_MODES:
        return _CRAFT_PROMPTS[message.styleKey].format(subject=_SUBJECTS[mode]) + CRAFT_RULES
    return _PROMPTS[message.styleKey].format(subject=_SUBJECTS[mode])
