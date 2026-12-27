"""Deterministic CPU fixture adapter. Runtime guard lives in the beta handler."""
from __future__ import annotations

import io
from PIL import Image, ImageDraw
from app.providers.base import ImageProvider, ProviderCapabilities, ProviderJob


def fixture_png() -> bytes:
    # Uniform light edges make this fixed local-only fixture eligible for the
    # optional CPU pattern-preview source gate.
    image = Image.new("RGB", (192, 128), "#fefefe")
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 20, 80, 95), fill="#4692ac")
    draw.ellipse((106, 32, 160, 86), fill="#ed936a")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class MockProvider(ImageProvider):
    CAPABILITIES = ProviderCapabilities(
        image_to_image=True,
        reference_image_generation=True,
        execution_mode="SYNCHRONOUS",
        negative_prompt=True,
    )

    def submit(self, message, model, provider, *, source_bytes=None, deadline_epoch=None):
        from app.task_deadline import remaining_budget_seconds
        remaining_budget_seconds(deadline_epoch)
        return ProviderJob(message.taskId, image=fixture_png())

    def generate(self, message, model, provider):
        return fixture_png()

    def estimate_cost(self, model, provider):
        return {"amount": 0.0, "currency": "CNY", "basis": "mock_no_remote_calls"}

    def health_check(self, provider):
        return {"provider": provider.name, "enabled": provider.enabled, "configured": True,
                "stage": "LOCAL_CONFIG_ONLY", "networkVerified": False}
