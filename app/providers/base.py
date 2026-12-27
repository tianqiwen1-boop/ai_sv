from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import time
from typing import Any

from app.errors import NonRetryableError


_EXECUTION_SYNC = "SYNCHRONOUS"
_EXECUTION_ASYNC = "ASYNCHRONOUS"


@dataclass(frozen=True)
class ProviderCapabilities:
    """Provider behavior exposed to routing and release preflight.

    Values describe the adapter path that is actually callable. A false value
    lets the shared contract represent unsupported controls without pretending
    that every upstream implements them.
    """

    image_to_image: bool = False
    reference_image_generation: bool = False
    execution_mode: str = _EXECUTION_SYNC
    aspect_ratio: bool = False
    seed: bool = False
    reference_strength: bool = False
    negative_prompt: bool = False
    cost_estimate: bool = True
    cancel: bool = False
    supported_aspect_ratios: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.execution_mode not in {_EXECUTION_SYNC, _EXECUTION_ASYNC}:
            raise ValueError("invalid provider execution mode")
        if self.supported_aspect_ratios and not self.aspect_ratio:
            raise ValueError("aspect-ratio values require aspect-ratio support")

    def supports(self, capability: str) -> bool:
        key = str(capability or "").strip().lower().replace("-", "_")
        aliases = {
            "reference_image": "reference_image_generation",
            "reference_generation": "reference_image_generation",
            "async": "asynchronous",
            "sync": "synchronous",
            "estimated_cost": "cost_estimate",
        }
        key = aliases.get(key, key)
        if key == "synchronous":
            return self.execution_mode == _EXECUTION_SYNC
        if key == "asynchronous":
            return self.execution_mode == _EXECUTION_ASYNC
        if key not in {
            "image_to_image",
            "reference_image_generation",
            "aspect_ratio",
            "seed",
            "reference_strength",
            "negative_prompt",
            "cost_estimate",
            "cancel",
        }:
            return False
        return bool(getattr(self, key))

    def to_dict(self, estimated_cost: dict[str, Any]) -> dict[str, Any]:
        return {
            "imageToImage": self.image_to_image,
            "referenceImageGeneration": self.reference_image_generation,
            "executionMode": self.execution_mode,
            "aspectRatio": {
                "supported": self.aspect_ratio,
                "values": list(self.supported_aspect_ratios),
            },
            "seed": self.seed,
            "referenceStrength": self.reference_strength,
            "negativePrompt": self.negative_prompt,
            "costEstimate": {
                "supported": self.cost_estimate,
                **estimated_cost,
            },
            "cancel": self.cancel,
        }


@dataclass
class ProviderJob:
    id: str
    status: str = "SUCCEEDED"
    image: bytes | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizedProviderResult:
    """Canonical in-memory result. It is never logged or sent to Java."""

    image: bytes
    provider: str
    model: str
    execution_mode: str


from app.config import DownloadConfig, ModelConfig, ProviderConfig, provider_poll_settings
from app.models import GenerateMessage
from app.task_deadline import remaining_budget_seconds


class ImageProvider(ABC):
    """Shared image-generation provider interface."""

    CAPABILITIES = ProviderCapabilities()

    def __init__(self, download_config: DownloadConfig) -> None:
        self._download_config = download_config

    def submit(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        source_bytes: bytes | None = None,
        deadline_epoch: float | None = None,
    ) -> ProviderJob:
        """Compatibility adapter: synchronous providers complete in submit."""
        del source_bytes
        remaining_budget_seconds(deadline_epoch)
        result = ProviderJob(message.taskId, image=self.generate(message, model, provider))
        remaining_budget_seconds(deadline_epoch)
        return result

    def query(
        self,
        job: ProviderJob,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        timeout_seconds: float | None = None,
    ) -> ProviderJob:
        del model, provider, timeout_seconds
        return job

    def poll(
        self,
        job: ProviderJob,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        deadline_epoch: float | None = None,
    ) -> ProviderJob:
        provider_timeout, interval = provider_poll_settings(model)
        if deadline_epoch is not None:
            try:
                if isinstance(deadline_epoch, bool) or not math.isfinite(float(deadline_epoch)):
                    raise ValueError()
                deadline_epoch = float(deadline_epoch)
            except (TypeError, ValueError, OverflowError) as exc:
                raise NonRetryableError("TASK_DEADLINE_INVALID") from exc
        provider_deadline = time.monotonic() + provider_timeout
        while job.status in {"PENDING", "RUNNING"}:
            provider_remaining = provider_deadline - time.monotonic()
            task_remaining = (
                float("inf")
                if deadline_epoch is None
                else deadline_epoch - time.time()
            )
            remaining = min(provider_remaining, task_remaining)
            if remaining <= 0:
                if self.supports_capability("cancel", model, provider):
                    try:
                        self.cancel(job, model, provider)
                    except Exception:
                        pass
                if deadline_epoch is not None and task_remaining <= 0:
                    raise NonRetryableError("TASK_EXPIRED")
                raise NonRetryableError("PROVIDER_TIMEOUT")
            job = self.query(
                job,
                model,
                provider,
                timeout_seconds=remaining,
            )
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                raise NonRetryableError("TASK_EXPIRED")
            if time.monotonic() >= provider_deadline:
                raise NonRetryableError("PROVIDER_TIMEOUT")
            if job.status in {"PENDING", "RUNNING"}:
                task_remaining = (
                    float("inf")
                    if deadline_epoch is None
                    else deadline_epoch - time.time()
                )
                if task_remaining <= 0:
                    raise NonRetryableError("TASK_EXPIRED")
                sleep_for = min(
                    interval,
                    provider_deadline - time.monotonic(),
                    task_remaining,
                )
                if sleep_for <= 0:
                    continue
                time.sleep(sleep_for)
        if job.status != "SUCCEEDED":
            raise NonRetryableError("PROVIDER_FAILED")
        return job

    def fetch_result(
        self,
        job: ProviderJob,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        deadline_epoch: float | None = None,
    ) -> bytes:
        del model, provider
        remaining_budget_seconds(deadline_epoch)
        if not job.image:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        return job.image

    def cancel(
        self,
        job: ProviderJob,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> bool:
        """Return whether an official upstream cancellation was accepted."""
        del job, model, provider
        return False

    def normalize_result(
        self,
        job: ProviderJob,
        result: bytes | bytearray | memoryview,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> NormalizedProviderResult:
        if job.status != "SUCCEEDED":
            raise NonRetryableError("PROVIDER_FAILED")
        if not isinstance(result, (bytes, bytearray, memoryview)):
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        image = bytes(result)
        if not image:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        return NormalizedProviderResult(
            image=image,
            provider=provider.name,
            model=model.key,
            execution_mode=self.CAPABILITIES.execution_mode,
        )

    @staticmethod
    def normalize_error(error: Exception) -> dict[str, str]:
        """Never return provider payloads, request URLs, prompts or secrets."""
        allowed = {
            "PROVIDER_TIMEOUT",
            "PROVIDER_DISABLED",
            "PROVIDER_REJECTED",
            "PROVIDER_AUTH_FAILED",
            "PROVIDER_RATE_LIMITED",
            "PROVIDER_EMPTY_RESULT",
            "IMAGE_INVALID",
            "IMAGE_TOO_LARGE",
            "IMAGE_HOST_NOT_ALLOWED",
            "IMAGE_URL_UNSAFE",
            "SOURCE_REQUIRED",
            "ROUTE_MISMATCH",
            "TEMP_BETA_DISABLED",
            "PROVIDER_UNAVAILABLE",
            "PROVIDER_SUBMIT_UNCERTAIN",
            "PROVIDER_CANCELLED",
            "TASK_EXPIRED",
            "TASK_DEADLINE_INVALID",
            "PROVIDER_CAPABILITY_UNSUPPORTED",
            "CANARY_ACK_REQUIRED",
            "CANARY_ARGUMENT_INVALID",
            "CANARY_SOURCE_URL_INVALID",
            "CANARY_FIXTURE_INVALID",
            "CANARY_RECEIPT_DIRECTORY_INVALID",
            "CANARY_RECEIPT_PATH_INVALID",
            "CANARY_ROUTE_INVALID",
            "CANARY_COST_NOT_CONFIGURED",
            "CANARY_ALREADY_ATTEMPTED",
        }
        value = str(error)
        return {
            "code": value if value in allowed else "PROVIDER_FAILED",
            "message": "AI生成未完成，次数将自动返还，请稍后重试。",
        }

    def estimate_cost(
        self,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> dict[str, Any]:
        del provider
        value = model.extra.get("estimated_cost")
        if value in (None, ""):
            amount = None
        else:
            try:
                amount = float(value)
            except (TypeError, ValueError) as exc:
                raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
            if amount < 0 or not math.isfinite(amount):
                raise NonRetryableError("PROVIDER_UNAVAILABLE")
        return {
            "amount": amount,
            "currency": str(model.extra.get("currency", "CNY")),
            "basis": "configured_estimate_not_invoice",
        }

    def supports_capability(
        self,
        capability: str,
        model: ModelConfig | None = None,
        provider: ProviderConfig | None = None,
    ) -> bool:
        del model, provider
        return self.CAPABILITIES.supports(capability)

    def capability_manifest(
        self,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> dict[str, Any]:
        return self.CAPABILITIES.to_dict(self.estimate_cost(model, provider))

    def validate_request_capabilities(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        source_present: bool,
    ) -> None:
        if source_present and not self.supports_capability(
            "image_to_image", model, provider
        ):
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
        if source_present and not self.supports_capability(
            "reference_image_generation", model, provider
        ):
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")

        aspect_ratio = str(getattr(message, "aspectRatio", None) or "").strip()
        if aspect_ratio:
            if not self.supports_capability("aspect_ratio", model, provider):
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
            allowed = self.CAPABILITIES.supported_aspect_ratios
            if allowed and aspect_ratio not in allowed:
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")

        if getattr(message, "seed", None) is not None and not self.supports_capability(
            "seed", model, provider
        ):
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")

        if str(message.negativePromptTemplate or "").strip() and not self.supports_capability(
            "negative_prompt", model, provider
        ):
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")

        strength = getattr(message, "referenceStrength", None)
        if strength is not None:
            if not self.supports_capability("reference_strength", model, provider):
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
            try:
                strength_value = float(strength)
            except (TypeError, ValueError) as exc:
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED") from exc
            if not math.isfinite(strength_value) or not 0.0 <= strength_value <= 1.0:
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")

    def health_check(self, provider: ProviderConfig) -> dict[str, Any]:
        """Local preflight only; no billable generation or account probe."""
        configured = bool(provider.api_key) and (
            provider.type != "jimeng" or bool(provider.api_secret)
        )
        return {
            "provider": provider.name,
            "enabled": provider.enabled,
            "configured": configured,
            "stage": "LOCAL_CONFIG_ONLY",
            "networkVerified": False,
        }

    @abstractmethod
    def generate(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> bytes:
        ...
