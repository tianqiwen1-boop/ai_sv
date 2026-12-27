from __future__ import annotations

import importlib
import logging
from dataclasses import replace

from app.config import AppConfig
from app.errors import NonRetryableError
from app.models import GenerateMessage
from app.providers.base import ImageProvider
from app.pattern_source_policy import RESIZE_V1, PIXEL_EXACT_V2

logger = logging.getLogger(__name__)

_PROVIDER_IMPORTS: dict[str, tuple[str, str]] = {
    "jimeng": ("app.providers.jimeng", "JimengProvider"),
    "seedream": ("app.providers.seedream", "SeedreamProvider"),
    "hunyuan": ("app.providers.hunyuan", "HunyuanProvider"),
    "gemini": ("app.providers.gemini", "GeminiProvider"),
    "retrodiffusion": ("app.providers.retrodiffusion", "RetroDiffusionProvider"),
    "mock": ("app.providers.mock", "MockProvider"),
}


class ImageGenerator:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._instances: dict[str | tuple[str, str], ImageProvider] = {}

    def _get_provider_instance(self, provider_type: str, *, pattern_source_policy=RESIZE_V1) -> ImageProvider:
        if pattern_source_policy not in (RESIZE_V1, PIXEL_EXACT_V2):
            raise NonRetryableError("PATTERN_SOURCE_POLICY_INVALID")
        if pattern_source_policy == PIXEL_EXACT_V2 and (
                provider_type != "seedream" or self._config.download.pattern_source_policy != PIXEL_EXACT_V2):
            raise NonRetryableError("PATTERN_SOURCE_POLICY_UNAVAILABLE")
        key = provider_type if pattern_source_policy == RESIZE_V1 else (provider_type, pattern_source_policy)
        if key not in self._instances:
            target = _PROVIDER_IMPORTS.get(provider_type)
            if target is None:
                raise NonRetryableError(f"unsupported provider type: {provider_type}")

            module_name, class_name = target
            try:
                module = importlib.import_module(module_name)
                provider_cls = getattr(module, class_name)
            except Exception as exc:
                raise NonRetryableError(f"failed to load provider {provider_type}: {exc}") from exc

            download = replace(self._config.download, pattern_source_policy=pattern_source_policy)
            self._instances[key] = provider_cls(download)
        return self._instances[key]

    def generate(self, message: GenerateMessage) -> bytes:
        model, provider_cfg = self._config.get_model_with_provider(message.modelKey)
        instance = self._get_provider_instance(provider_cfg.type)
        # Provider/model selection is immutable for a task.  A provider error is
        # surfaced to the caller and never triggers a second billable provider.
        return instance.generate(message, model, provider_cfg)
