"""Temporary beta profile within the existing Rabbit -> Provider -> callback chain."""
from __future__ import annotations

import hashlib
import logging
import re
import time
from app.beta_images import (
    fetch_image, label_preview, normalize_image, normalize_pattern_source, preview_label_font, require_generated_content,
)
from app.beta_ledger import AI_PREVIEW, PATTERN, BetaLedger
from app.beta_prompts import subject_mode
from app.beta_styles import prompt_version, validate_style_route
from app.errors import NonRetryableError, PermanentProcessingError, RetryableProcessingError
from app.models import CallbackPayload, GenerateMessage
from app.providers.base import ImageProvider
from app.provider_cost import freeze_provider_cost
from app.task_deadline import TaskDeadline
from app.pattern_compiler import JavaPatternCompiler, PatternCompileUnavailable, PatternCompileTimeout
from app.domestic_background import prepare_background_removal
from app.pattern_source_policy import task_config, RESIZE_V1

logger = logging.getLogger(__name__)
PROFILE = "TEMP_EXTERNAL_API_BETA_V1"
PATTERN_CONTRACT = "CPU_PATTERN_RESULT_V1"
PATTERN_RECIPE = "JAVA_STABLE_V1"
PATTERN_KIND = "EXPERIENCE_PATTERN"
PATTERN_BRAND = "MARD"
PATTERN_AXES = frozenset((32, 40, 48))


class TempBetaHandler:
    def __init__(self, generator, storage, callback):
        # Check the packaged font before consuming tasks that could cost provider fees.
        preview_label_font(18)
        self._generator = generator
        self._config = generator._config
        self._storage = storage
        self._callback = callback
        self._ledger = BetaLedger(self._config.service.temp_beta_ledger_path)
        self._pattern_compiler = JavaPatternCompiler(self._config.service)

    def handle(self, body: bytes):
        started = time.monotonic()
        try:
            message = GenerateMessage.model_validate_json(body)
        except Exception as exc:
            # Never dump raw input, signed source URL, or Pydantic field values in logs.
            raise PermanentProcessingError("BETA_INVALID_MESSAGE") from exc
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", message.taskId):
            raise PermanentProcessingError("BETA_INVALID_TASK_ID")
        # Optional fields absent from an older snapshot must not change its
        # durable identity. A non-null new recipe is part of that identity.
        fingerprint = hashlib.sha256(message.model_dump_json(
            exclude={name for name in ("patternSizingMode", "generationRecipeVersion", "backgroundRemovalRecipe", "deferPatternCompilation")
                     if getattr(message, name) is None}
        ).encode()).hexdigest()
        try:
            deadline = TaskDeadline.from_message(message, self._config.service.task_timeout_seconds)
            deadline.require_active()
        except NonRetryableError as exc:
            code = str(exc)
            if code not in {"TASK_EXPIRED", "TASK_DEADLINE_INVALID"}:
                raise
            self._finish_pre_submit_failure(message, fingerprint, code, started)
            return

        pattern_requested = self._pattern_preview_requested(message)
        try:
            existing = self._ledger.claim(
                message.taskId,
                fingerprint,
                message.providerKey,
                message.modelKey,
                pattern_requested=pattern_requested,
                task_expires=deadline.expires_at_epoch,
            )
        except NonRetryableError as exc:
            code = str(exc)
            if code not in {"TASK_EXPIRED", "TASK_DEADLINE_INVALID"}:
                raise
            self._finish_pre_submit_failure(message, fingerprint, code, started)
            return
        if existing:
            self._replay_task(message.taskId)
            return

        instance = None
        model = provider = None
        cost = {"amount": None, "currency": None}
        cost_snapshot = None
        provider_output = None
        preview_event = None
        callback_pending = False
        try:
            deadline.require_active()
            if not self._config.service.temp_beta_enabled or message.pipelineProfile != PROFILE:
                raise NonRetryableError("TEMP_BETA_DISABLED")
            if message.resultKind != "AI_DESIGN_PREVIEW" or subject_mode(message) not in {"auto", "person", "cat", "dog"}:
                raise NonRetryableError("ROUTE_MISMATCH")
            if message.replayAssetId:
                raise NonRetryableError("ROUTE_MISMATCH")
            model, provider = self._config.get_model_with_provider(message.modelKey)
            if message.providerKey and message.providerKey != provider.name:
                raise NonRetryableError("ROUTE_MISMATCH")
            if provider.type not in {"jimeng", "seedream", "gemini", "retrodiffusion", "mock"}:
                raise NonRetryableError("PROVIDER_REJECTED")
            if provider.type == "mock" and not self._config.service.temp_beta_local_mode:
                raise NonRetryableError("PROVIDER_REJECTED")
            validate_style_route(message, model, provider, local_mock=self._config.service.temp_beta_local_mode)
            source_config = task_config(message, self._config, provider.type)
            background = prepare_background_removal(message, source_config, provider)
            logger.info("beta prompt snapshot taskId=%s version=%s", message.taskId, prompt_version(message))
            instance = (self._generator._get_provider_instance(provider.type)
                        if source_config.download.pattern_source_policy == RESIZE_V1 else
                        self._generator._get_provider_instance(provider.type,
                            pattern_source_policy=source_config.download.pattern_source_policy))
            estimate = instance.estimate_cost(model, provider)
            if background is not None:
                estimate = background.include_in_budget(estimate, message.workflowCostLimitCnyMicros)
            cost_snapshot = freeze_provider_cost(estimate, mock=provider.type == "mock")
            cost = {
                "amount": None if cost_snapshot.estimatedAmountMicros is None else cost_snapshot.estimatedAmountMicros / 1_000_000,
                "currency": cost_snapshot.currency,
            }
            self._ledger.freeze_cost(message.taskId, cost_snapshot)
            try:
                self._callback.send_payload(
                    CallbackPayload(
                        taskId=message.taskId,
                        traceId=message.traceId,
                        callbackPhase=AI_PREVIEW,
                        status="PROCESSING",
                        resultKind="AI_DESIGN_PREVIEW",
                        provider=provider.name,
                        model=model.key,
                    )
                )
            except Exception:
                logger.warning("beta processing callback pending taskId=%s", message.taskId)

            if provider.type == "mock":
                from app.providers.mock import fixture_png

                source = fixture_png()
            else:
                if not message.imageUrl:
                    raise NonRetryableError("SOURCE_REQUIRED")
                source = normalize_image(
                    fetch_image(
                        message.imageUrl,
                        self._config.download,
                        deadline_epoch=deadline.expires_at_epoch,
                    ),
                    self._config.download,
                )
            # Normalize only the runtime copy after claiming the unmodified MQ
            # fingerprint. Legacy snapshots and durable redelivery identity stay intact.
            routed = (message if subject_mode(message) == message.mode
                      else message.model_copy(update={"mode": subject_mode(message)}))
            inline_cartoon = provider.type == "seedream" and message.styleKey == "cartoon"
            if provider.type in {"jimeng", "seedream"} and not inline_cartoon:
                clean_source = self._storage.upload_png(message.taskId, source, variant="beta-source")
                routed = routed.model_copy(update={"imageUrl": clean_source.url})
            instance.validate_request_capabilities(routed, model, provider, source_present=bool(source))
            # Gate the generation submission on the hard absolute deadline.
            deadline.require_active()
            job = instance.submit(
                routed,
                model,
                provider,
                source_bytes=source,
                deadline_epoch=deadline.expires_at_epoch,
            )
            self._ledger.remote_job(message.taskId, job.id)
            job = instance.poll(job, model, provider, deadline_epoch=deadline.expires_at_epoch)
            deadline.require_active()
            fetched_result = instance.fetch_result(
                job, model, provider, deadline_epoch=deadline.expires_at_epoch
            )
            deadline.require_active()
            normalized_result = instance.normalize_result(job, fetched_result, model, provider)
            provider_output = normalize_pattern_source(normalized_result.image, source_config.download)
            require_generated_content(provider_output)
            deadline.require_active()
            pattern_source = self._storage.upload_png(message.taskId, provider_output, variant="beta-pattern-source")
            if pattern_source.key != f"temp-ai-output/{message.taskId}/pattern-source.png":
                raise NonRetryableError("PATTERN_SOURCE_KEY_INVALID")
            if background is not None:
                processed = background.process(message.taskId, pattern_source.key, provider_output,
                                               deadline_epoch=deadline.expires_at_epoch)
                deadline.require_active()
                # Same private key: existing task deletion and retention include
                # both an interrupted raw source and the final transparent PNG.
                # An already transparent source needs no second storage write.
                if processed != provider_output:
                    require_generated_content(processed)
                    provider_output = processed
                    pattern_source = self._storage.upload_png(message.taskId, provider_output, variant="beta-pattern-source")
                    if pattern_source.key != f"temp-ai-output/{message.taskId}/pattern-source.png":
                        raise NonRetryableError("PATTERN_SOURCE_KEY_INVALID")
            output = label_preview(
                provider_output,
                self._config.download,
                task_id=message.taskId,
                provider=provider.name,
            )
            deadline.require_active()
            stored = self._storage.upload_png(message.taskId, output, variant="beta-preview")
            deadline.require_active()
            # Store only the private object key in the durable outbox. Signed URLs
            # are deliberately transient and Java re-authorizes object reads.
            preview = CallbackPayload(
                taskId=message.taskId,
                traceId=message.traceId,
                callbackPhase=AI_PREVIEW,
                status="SUCCESS",
                aiImageKey=stored.key,
                patternSourceKey=pattern_source.key,
                patternSourceSha256=hashlib.sha256(provider_output).hexdigest(),
                patternSourcePolicy=message.patternSourcePolicy,
                resultKind="AI_DESIGN_PREVIEW",
                provider=provider.name,
                model=model.key,
                success=True,
                durationMs=max(0, int((time.monotonic() - started) * 1000)),
                estimatedCost=cost["amount"],
                currency=cost["currency"],
                providerCost=cost_snapshot,
                perfectPixelStatus="SKIPPED_AI_DESIGN_PREVIEW",
            )
            # This commit is the preview durability point. Pattern work never
            # starts before it, so a crash cannot hide a successfully stored preview.
            preview_event = self._ledger.record_event(
                message.taskId,
                AI_PREVIEW,
                preview.model_dump(mode="json", exclude_none=True),
            )
        except Exception as exc:
            normalized = instance.normalize_error(exc) if instance is not None else ImageProvider.normalize_error(exc)
            failed = CallbackPayload(
                taskId=message.taskId,
                traceId=message.traceId,
                callbackPhase=AI_PREVIEW,
                status="FAILED",
                success=False,
                resultKind="AI_DESIGN_PREVIEW",
                provider=provider.name if provider else message.providerKey,
                model=model.key if model else message.modelKey,
                durationMs=max(0, int((time.monotonic() - started) * 1000)),
                estimatedCost=cost["amount"],
                currency=cost["currency"],
                providerCost=cost_snapshot,
                errorCode=normalized["code"],
                errorMessage=normalized["message"],
            )
            preview_event = self._ledger.record_event(
                message.taskId,
                AI_PREVIEW,
                failed.model_dump(mode="json", exclude_none=True),
            )

        try:
            self._deliver(preview_event)
        except RetryableProcessingError:
            callback_pending = True

        if preview_event.get("status") != "SUCCESS":
            if callback_pending:
                raise RetryableProcessingError("BETA_CALLBACK_PENDING")
            return

        logger.info(
            "beta preview terminal taskId=%s provider=%s model=%s durationMs=%s success=true estimatedCost=%s currency=%s",
            preview_event["taskId"],
            preview_event.get("provider"),
            preview_event.get("model"),
            preview_event.get("durationMs"),
            preview_event.get("estimatedCost"),
            preview_event.get("currency"),
        )

        if pattern_requested:
            pattern_event = self._pattern_event(
                message,
                provider_output,
                deadline,
                provider.name,
                model.key,
                preview_ready=not callback_pending,
            )
            committed_pattern = self._ledger.record_event(message.taskId, PATTERN, pattern_event)
            # Preserve observable phase order if the preview callback is offline.
            if not callback_pending:
                try:
                    self._deliver(committed_pattern)
                except RetryableProcessingError:
                    callback_pending = True
        if callback_pending:
            raise RetryableProcessingError("BETA_CALLBACK_PENDING")

    def _pattern_event(self, message, provider_output, deadline, provider_name, model_key, *, preview_ready=True):
        pattern_started = time.monotonic()
        try:
            if not self._config.service.temp_beta_pattern_preview_enabled:
                raise PatternCompileUnavailable("PATTERN_COMPILER_DISABLED")
            if not preview_ready:
                # Java must have acknowledged the private source binding first.
                # Its retry endpoint can compile that source without another Provider call.
                raise PatternCompileUnavailable("PATTERN_PREVIEW_PENDING")
            axis = self._pattern_preview_axis(message)
            result = self._compile_pattern_preview(
                message.taskId, provider_output, axis, deadline
            )
            return CallbackPayload(
                taskId=message.taskId,
                traceId=message.traceId,
                callbackPhase=PATTERN,
                status="SUCCESS",
                success=True,
                resultKind="AI_DESIGN_PREVIEW",
                provider=provider_name,
                model=model_key,
                patternResult=result,
                patternExperienceStatus="AVAILABLE",
                patternDurationMs=max(0, int((time.monotonic() - pattern_started) * 1000)),
                finalGridWidth=result["width"],
                finalGridHeight=result["height"],
            ).model_dump(mode="json", exclude_none=True)
        except Exception as exc:
            if isinstance(exc, PatternCompileTimeout) or str(exc) == "TASK_EXPIRED":
                code = "PATTERN_TIMEOUT"
            elif isinstance(exc, PatternCompileUnavailable):
                code = str(exc) if str(exc) in {
                    "PATTERN_PREVIEW_PENDING", "PATTERN_COMPILER_HTTP_FAILED",
                    "PATTERN_COMPILER_RESPONSE_INVALID", "PATTERN_COMPILER_REJECTED",
                } else "PATTERN_COMPILER_UNAVAILABLE"
            else:
                code = "PATTERN_UNAVAILABLE"
            logger.warning(
                "beta pattern experience unavailable taskId=%s errorClass=%s",
                message.taskId,
                type(exc).__name__,
            )
            return CallbackPayload(
                taskId=message.taskId,
                traceId=message.traceId,
                callbackPhase=PATTERN,
                status="FAILED",
                success=False,
                resultKind="AI_DESIGN_PREVIEW",
                provider=provider_name,
                model=model_key,
                patternExperienceStatus="UNAVAILABLE",
                patternDurationMs=max(0, int((time.monotonic() - pattern_started) * 1000)),
                errorCode=code,
                errorMessage="体验图纸本次未生成，AI 参考图仍可使用。",
            ).model_dump(mode="json", exclude_none=True)

    def _finish_pre_submit_failure(self, message, fingerprint, code, started):
        normalized = ImageProvider.normalize_error(NonRetryableError(code))
        payload = CallbackPayload(
            taskId=message.taskId,
            traceId=message.traceId,
            callbackPhase=AI_PREVIEW,
            status="FAILED",
            success=False,
            resultKind="AI_DESIGN_PREVIEW",
            provider=message.providerKey,
            model=message.modelKey,
            durationMs=max(0, int((time.monotonic() - started) * 1000)),
            errorCode=normalized["code"],
            errorMessage=normalized["message"],
        )
        terminal = self._ledger.finish_pre_submit_failure(
            message.taskId,
            fingerprint,
            message.providerKey,
            message.modelKey,
            payload.model_dump(mode="json", exclude_none=True),
        )
        logger.info("beta task rejected before provider taskId=%s errorCode=%s", message.taskId, code)
        self._deliver(terminal)

    def _deliver(self, payload):
        try:
            self._callback.send_payload(CallbackPayload.model_validate(payload))
            self._ledger.delivered(payload["taskId"], payload.get("callbackPhase") or AI_PREVIEW)
        except Exception as exc:
            raise RetryableProcessingError("BETA_CALLBACK_PENDING") from exc

    def _replay_task(self, task_id):
        for payload in self._ledger.events(task_id):
            self._deliver(payload)

    def recover_outbox(self):
        self._ledger.expire_orphans()
        # Two ordered passes can deliver preview then pattern in one recovery tick.
        for _ in range(2):
            pending = self._ledger.pending()
            if not pending:
                break
            delivered_any = False
            for payload in pending:
                try:
                    self._deliver(payload)
                    delivered_any = True
                except RetryableProcessingError:
                    logger.warning(
                        "beta callback deferred taskId=%s phase=%s",
                        payload["taskId"],
                        payload.get("callbackPhase"),
                    )
            if not delivered_any:
                break

    def _pattern_preview_requested(self, message: GenerateMessage) -> bool:
        return bool(
            message.deferPatternCompilation is not True
            and message.sourceContractVersion == PATTERN_CONTRACT
            and (message.converterRecipe or "").strip().upper() in {PATTERN_RECIPE, "CLEANFLAT_DIRECT_V1"}
        )

    @staticmethod
    def _pattern_preview_axis(message: GenerateMessage) -> int:
        axis = message.defaultGrid
        if (
            message.brand != PATTERN_BRAND
            or message.mirror is not False
            or axis not in PATTERN_AXES
            or message.gridMin != axis
            or message.gridMax != axis
            or message.candidateGrids != [axis]
        ):
            raise ValueError("PATTERN_TASK_SNAPSHOT_INVALID")
        if message.patternSizingMode == "AUTO_CONTINUOUS_V3":
            return -2
        if message.patternSizingMode == "AUTO_CRAFT_V2":
            return -1
        return 0 if message.patternSizingMode == "AUTO_DETAIL_V1" else axis

    def _compile_pattern_preview(self, task_id: str, image_bytes: bytes, long_axis: int, deadline):
        return self._pattern_compiler.compile(
            task_id, image_bytes, long_axis, deadline_epoch=deadline.expires_at_epoch
        )
