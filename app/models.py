from typing import Any, Literal

from pydantic import BaseModel, Field, model_serializer
from app.provider_cost import ProviderCostSnapshot


class GenerateMessage(BaseModel):
    @model_serializer(mode="wrap")
    def _serialize_optional_background_recipe(self, serializer):
        payload = serializer(self)
        # Preserve legacy MQ serialization/fingerprints, including callers that
        # serialize this model before hashing it. An opted-in recipe stays bound.
        for name in ("backgroundRemovalRecipe", "workflowCostLimitCnyMicros", "deferPatternCompilation", "patternSourcePolicy"):
            if getattr(self, name) is None:
                payload.pop(name, None)
        return payload

    taskId: str
    imageUrl: str = ""
    userPrompt: str | None = None
    style: str
    promptTemplate: str | None = None
    negativePromptTemplate: str | None = None
    modelKey: str | None = None
    sizeMode: str | None = None
    sizePreset: str | None = None
    sizePresetName: str | None = None
    gridMin: int | None = None
    gridMax: int | None = None
    candidateGrids: list[int] | None = None
    defaultGrid: int | None = None
    # Java owns automatic selection; None retains queued fixed-size tasks.
    patternSizingMode: Literal["AUTO_CONTINUOUS_V3", "AUTO_CRAFT_V2", "AUTO_DETAIL_V1", "FIXED"] | None = None
    # Server-owned recipe snapshot; absence preserves queued prompt semantics.
    generationRecipeVersion: Literal["SUBJECT_ISOLATION_V1"] | None = None
    # Absence retains V1 for queued tasks, regardless of worker rollout capability.
    patternSourcePolicy: Literal["PATTERN_SOURCE_RESIZE_V1", "PATTERN_SOURCE_PIXEL_EXACT_V2"] | None = None
    # Java-owned snapshots. An enabled worker alone never changes old jobs.
    backgroundRemovalRecipe: Literal["COS_CI_MATTING_V1"] | None = None
    workflowCostLimitCnyMicros: int | None = Field(default=None, strict=True, ge=1, le=10_000_000_000)
    brand: str | None = None
    colorCount: int | None = None
    mirror: bool | None = None
    skipPerfectPixel: bool | None = None
    pipelineProfile: str | None = None
    deferPatternCompilation: bool | None = None
    sourceContractVersion: str | None = None
    converterRecipe: str | None = None
    traceId: str | None = None
    replayAssetId: str | None = None
    createdAt: str | None = None
    expiresAt: str | None = None
    providerKey: str | None = None
    resultKind: str | None = None
    mode: str | None = None
    # Stable product style; subject mode remains independently auto/person/cat/dog.
    # None preserves already queued legacy single-model Beta tasks.
    styleKey: str | None = None
    # Optional provider controls are validated against the selected adapter's
    # advertised capabilities before any billable submission.
    aspectRatio: str | None = None
    seed: int | None = None
    referenceStrength: float | None = None


class CallbackPayload(BaseModel):
    taskId: str
    traceId: str | None = None
    callbackPhase: str | None = None
    status: str
    aiImageUrl: str | None = None
    aiImageKey: str | None = None
    patternSourceKey: str | None = None
    patternSourceSha256: str | None = None
    patternSourcePolicy: Literal["PATTERN_SOURCE_RESIZE_V1", "PATTERN_SOURCE_PIXEL_EXACT_V2"] | None = None
    rawAiImageUrl: str | None = None
    rawAiImageKey: str | None = None
    sizeMode: str | None = None
    gridMin: int | None = None
    gridMax: int | None = None
    detectedGridWidth: int | None = None
    detectedGridHeight: int | None = None
    finalGridWidth: int | None = None
    finalGridHeight: int | None = None
    perfectPixelStatus: str | None = None
    perfectPixelError: str | None = None
    patternResult: dict[str, Any] | None = None
    patternExperienceStatus: str | None = None
    patternDurationMs: int | None = None
    errorMessage: str | None = None
    resultKind: str | None = None
    provider: str | None = None
    model: str | None = None
    durationMs: int | None = None
    success: bool | None = None
    estimatedCost: float | None = None
    currency: str | None = None
    providerCost: ProviderCostSnapshot | None = None
    errorCode: str | None = None
