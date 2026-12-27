"""Task-owned source semantics, separate from the worker's rollout capability."""
from dataclasses import replace
from app.errors import NonRetryableError

RESIZE_V1 = "PATTERN_SOURCE_RESIZE_V1"
PIXEL_EXACT_V2 = "PATTERN_SOURCE_PIXEL_EXACT_V2"


def task_config(message, config, provider_type):
    policy = message.patternSourcePolicy or RESIZE_V1
    if policy not in (RESIZE_V1, PIXEL_EXACT_V2):
        raise NonRetryableError("PATTERN_SOURCE_POLICY_INVALID")
    if policy == PIXEL_EXACT_V2 and (
            provider_type != "seedream" or config.download.pattern_source_policy != PIXEL_EXACT_V2):
        raise NonRetryableError("PATTERN_SOURCE_POLICY_UNAVAILABLE")
    # Never mutate the shared configuration or a provider used by another task.
    return replace(config, download=replace(config.download, pattern_source_policy=policy))
