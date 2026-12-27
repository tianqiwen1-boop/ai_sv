"""Offline versioned contract checks. No credentials, sockets, services or database.

Run using the already-installed ai_sv virtualenv, with -I -B; this file pins
its import root so it cannot silently test a different checkout's app package.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

test_ark_value = "offline-dummy"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from PIL import Image

from app.beta_images import normalize_image
from app.beta_styles import STYLES, style_prompt, validate_style_route
from app.config import ConfigError, DownloadConfig, ModelConfig, ProviderConfig, load_config, validate_config
from app.domestic_background import prepare_background_removal
from app.errors import NonRetryableError
from app.generator import ImageGenerator
from app.models import GenerateMessage
from app.pattern_source_policy import PIXEL_EXACT_V2, RESIZE_V1, task_config
from app.providers.seedream import SeedreamProvider
from app.seedream_routes import OLD_SEEDREAM_ROUTE, PRO_SEEDREAM_ROUTE, SEEDREAM_ROUTES, seedream_route
from datetime import datetime, timezone


def png(width=64, height=32):
    stream = io.BytesIO()
    Image.new("RGB", (width, height), (120, 60, 20)).save(stream, "PNG")
    return stream.getvalue()


class SeedreamRouteRegistryTests(unittest.TestCase):
    def setUp(self):
        self.guards = ExitStack()
        self.addCleanup(self.guards.close)
        self.now = self.guards.enter_context(patch("app.seedream_routes._now",
                                                   return_value=datetime(2026, 11, 1, tzinfo=timezone.utc)))
        self.guards.enter_context(patch.dict(os.environ, {}, clear=True))
        self.guards.enter_context(patch("socket.socket", side_effect=AssertionError("offline: socket forbidden")))
        self.guards.enter_context(patch("socket.create_connection", side_effect=AssertionError("offline: connection forbidden")))
        # Deterministic DNS data only; URL validation itself remains real.
        self.guards.enter_context(patch("socket.getaddrinfo", return_value=[
            (2, 1, 6, "", ("93.184.216.34", 443)),
        ]))
        self.guards.enter_context(patch("requests.sessions.Session.request", side_effect=AssertionError("offline: HTTP forbidden")))
        self.guards.enter_context(patch("sqlite3.connect", side_effect=AssertionError("offline: database forbidden")))
        self.download = DownloadConfig(1, 0, 20, allowed_source_hosts=["source.example.test"])
        self.provider = ProviderConfig("seedream", "seedream", api_key="offline-dummy")
        self.model = ModelConfig("seedream-4-5", "seedream", True, "doubao-seedream-4-5-251128", {"style_enabled": True})
        self.message = GenerateMessage(
            taskId="offline-old-route", style="cartoon", mode="auto", styleKey="cartoon",
            modelKey="seedream-4-5", providerKey="seedream", pipelineProfile="TEMP_EXTERNAL_API_BETA_V1",
        )
        self.adapter = SeedreamProvider(self.download)
        self.addCleanup(self.adapter._session.close)

    def config(self, **overrides):
        values = {
            "SEEDREAM_LEGACY_ENABLED": "true",
            "CALLBACK_URL": "https://callback.example.test/ai/callback", "AI_CALLBACK_TOKEN": "offline-dummy",
            "S3_ACCESS_KEY": "offline-dummy", "S3_SECRET_KEY": "offline-dummy",
            "S3_BUCKET": "offline-dummy", "S3_PUBLIC_BASE_URL": "https://storage.example.test",
        }
        values.update(overrides)
        with patch.dict(os.environ, values, clear=True):
            return load_config(str(ROOT / "config" / "config.beta.yaml"))

    def submit(self, *, message=None, model=None, provider=None, source=None, status=200, body=None, transport=None):
        response = Mock(status_code=status)
        if body is None:
            import base64
            body = {"data": [{"b64_json": base64.b64encode(png()).decode("ascii")}]}
        response.iter_content.return_value = [json.dumps(body).encode()]
        session = Mock()
        if transport is None:
            session.post.return_value = response
        else:
            session.post.side_effect = transport
        self.last_session, self.last_response = session, response
        with patch("app.providers.seedream.requests.Session", return_value=session):
            return self.adapter.submit(
                message or self.message, model or self.model, provider or self.provider,
                source_bytes=png() if source is None else source, deadline_epoch=time.time() + 60,
            )

    def test_private_beta_assets_are_not_cacheable(self):
        from app.storage import ImageStorage
        settings = replace(self.config().storage, access_key="test-only", secret_key="test-only")
        with patch("app.storage.boto3.client") as client:
            client.return_value.generate_presigned_url.return_value = "https://synthetic.invalid/image"
            storage = ImageStorage(settings)
            for variant in ("beta-source", "beta-preview", "beta-pattern-source"):
                stored = storage.upload_png("synthetic_task", png(), variant)
                args = client.return_value.put_object.call_args.kwargs
                self.assertEqual(args["Key"], stored.key)
                self.assertEqual(args["ACL"], "private")
                self.assertEqual(args["CacheControl"], "private, no-store")
                self.assertEqual(client.return_value.generate_presigned_url.call_args.kwargs["Params"]["Key"], stored.key)

    def test_two_explicit_bindings(self):
        self.assertEqual(tuple(SEEDREAM_ROUTES), ("seedream-4-5", "seedream-5-0-pro"))
        self.assertIs(seedream_route("seedream-4-5"), OLD_SEEDREAM_ROUTE)
        self.assertEqual(OLD_SEEDREAM_ROUTE.remote_model, "doubao-seedream-4-5-251128")
        self.assertEqual(OLD_SEEDREAM_ROUTE.provider_type, "seedream")

    def test_unknown_null_and_nonexact_aliases_reject(self):
        for alias in (None, "", " seedream-4-5", "SEEDREAM-4-5", "seedream-4-5 ", "seedream",
                      "doubao-seedream-4-5-251128", "seedream-5-5", "seedream-flash", "seedream-pro", "other", [], 45):
            with self.subTest(alias=alias), self.assertRaisesRegex(NonRetryableError, "^ROUTE_MISMATCH$"):
                seedream_route(alias)

    def test_registry_is_immutable(self):
        with self.assertRaises(TypeError):
            SEEDREAM_ROUTES["new"] = OLD_SEEDREAM_ROUTE
        with self.assertRaises(TypeError):
            del SEEDREAM_ROUTES["seedream-4-5"]
        with self.assertRaises(AttributeError):
            SEEDREAM_ROUTES.clear()

    def test_record_and_nested_size_set_are_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            OLD_SEEDREAM_ROUTE.remote_model = "other"
        with self.assertRaises(AttributeError):
            OLD_SEEDREAM_ROUTE.allowed_sizes.add("8K")
        self.assertFalse(hasattr(OLD_SEEDREAM_ROUTE, "__dict__"))

    def test_historical_request_profile_constants(self):
        route = OLD_SEEDREAM_ROUTE
        self.assertEqual(route.base_url, "https://ark.cn-beijing.volces.com/api/v3")
        self.assertEqual(route.endpoint, route.base_url + "/images/generations")
        self.assertEqual(route.pipeline_profile, "TEMP_EXTERNAL_API_BETA_V1")
        self.assertEqual((route.default_size, route.allowed_sizes), ("2K", frozenset(("1K", "2K", "4K"))))
        self.assertEqual((route.response_format, route.sequential_image_generation, route.stream), ("b64_json", "disabled", False))
        self.assertEqual((route.target_axis, route.min_pixels, route.max_pixels, route.max_aspect_ratio), (2048, 3686400, 16777216, 16))

    def test_legacy_default_config_and_background_remain_unchanged(self):
        config = self.config()
        self.assertEqual(config.service.default_model, "jimeng-t2i-v40")
        self.assertEqual(config.get_model(None).req_key, "t2i_v40_jimeng")
        self.assertEqual(config.get_model("").key, "jimeng-t2i-v40")
        self.assertFalse(config.providers["seedream"].enabled)
        self.assertFalse(config.service.temp_beta_background_removal_enabled)
        self.assertIsNone(self.message.backgroundRemovalRecipe)
        self.assertIsNone(prepare_background_removal(self.message, config, self.provider))
        serialized = self.message.model_dump(mode="json")
        self.assertNotIn("backgroundRemovalRecipe", serialized)
        self.assertNotIn("workflowCostLimitCnyMicros", serialized)
        self.assertNotIn("patternSourcePolicy", serialized)
        self.assertNotIn("deferPatternCompilation", serialized)

    def test_seedream_config_route_and_existing_estimate_unchanged(self):
        config = self.config(TEMP_BETA_ENABLED="true", TEMP_BETA_LOCAL_MODE="true", SEEDREAM_ENABLED="true",
                             ARK_API_KEY=test_ark_value, AI_BETA_DEFAULT_MODEL="seedream-4-5")
        model, provider = config.get_model_with_provider(None)
        self.assertEqual((model.key, model.req_key, provider.type), ("seedream-4-5", "doubao-seedream-4-5-251128", "seedream"))
        self.assertEqual((model.extra["size"], model.extra["response_format"], model.extra["output_format"]), ("2K", "b64_json", "png"))
        self.assertEqual((model.extra["estimated_cost"], model.extra["currency"]), ("0.25", "CNY"))
        model.req_key = "unknown-current-contract"
        with self.assertRaisesRegex(ConfigError, "enabled seedream requires a fixed model"):
            validate_config(config)

    def test_cartoon_style_uses_same_old_binding_and_estimate(self):
        style = STYLES["cartoon"]
        self.assertEqual((style.provider, style.model, style.remote_model, style.currency, style.estimate),
                         ("seedream", "seedream-4-5", "doubao-seedream-4-5-251128", "CNY", 0.25))
        validate_style_route(self.message, self.model, self.provider)

    def test_full_fixed_cartoon_payload_and_one_shot_http_contract(self):
        self.submit()
        call = self.last_session.post.call_args
        self.assertEqual(call.args, ("https://ark.cn-beijing.volces.com/api/v3/images/generations",))
        import base64
        self.assertEqual(call.kwargs["json"], {
            "model": "doubao-seedream-4-5-251128", "prompt": style_prompt(self.message),
            "image": "data:image/png;base64," + base64.b64encode(normalize_image(png(), self.download)).decode("ascii"),
            "size": "2K", "response_format": "b64_json", "watermark": False,
            "sequential_image_generation": "disabled", "stream": False,
        })
        self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer offline-dummy", "Content-Type": "application/json"})
        self.assertFalse(call.kwargs["allow_redirects"])
        self.assertTrue(call.kwargs["stream"])
        self.assertFalse(self.last_session.trust_env)
        connect, read = call.kwargs["timeout"]
        self.assertGreater(connect, 0)
        self.assertLessEqual(connect, 10)
        self.assertGreater(read, 0)
        self.assertLessEqual(connect + read, 60)
        self.last_session.post.assert_called_once()
        self.last_session.close.assert_called_once()
        self.last_response.close.assert_called_once()

    def test_no_style_legacy_url_input_unchanged(self):
        url = "https://source.example.test/owned.png"
        self.submit(message=self.message.model_copy(update={"styleKey": None, "imageUrl": url}))
        self.assertEqual(self.last_session.post.call_args.kwargs["json"]["image"], url)
        with self.assertRaisesRegex(NonRetryableError, "^SOURCE_REQUIRED$"):
            self.submit(message=self.message.model_copy(update={"styleKey": None}))

    def test_fixed_size_labels_and_normalization_unchanged(self):
        for configured, expected in (("1K", "1K"), (" 2k ", "2K"), ("4K", "4K")):
            with self.subTest(configured=configured):
                self.submit(model=replace(self.model, extra={"style_enabled": True, "size": configured}))
                self.assertEqual(self.last_session.post.call_args.kwargs["json"]["size"], expected)
        for invalid in ("8K", "1024x1024", "", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(NonRetryableError, "^PROVIDER_CAPABILITY_UNSUPPORTED$"):
                self.submit(model=replace(self.model, extra={"style_enabled": True, "size": invalid}))

    def test_frozen_auto_sizing_modes_keep_original_formula_and_shape_check(self):
        for mode in ("AUTO_DETAIL_V1", "AUTO_CRAFT_V2", "AUTO_CONTINUOUS_V3"):
            for width, height in ((64, 64), (64, 32), (32, 512), (512, 32)):
                with self.subTest(mode=mode, source=(width, height)):
                    ratio = width / height
                    w, h = round(math.sqrt(2048 * 2048 * ratio)), round(math.sqrt(2048 * 2048 / ratio))
                    w, h = min(w, 16 * h), min(h, 16 * w)
                    # Tiny mocked result intentionally mismatches the requested output.
                    with self.assertRaisesRegex(NonRetryableError, "^IMAGE_INVALID$"):
                        self.submit(message=self.message.model_copy(update={"patternSizingMode": mode}), source=png(width, height))
                    self.assertEqual(self.last_session.post.call_args.kwargs["json"]["size"], f"{w}x{h}")

    def test_auto_output_matching_exact_shape_succeeds(self):
        import base64
        body = {"data": [{"b64_json": base64.b64encode(png(2048, 2048)).decode("ascii")}]}
        result = self.submit(message=self.message.model_copy(update={"patternSizingMode": "AUTO_CRAFT_V2"}), source=png(64, 64), body=body)
        with Image.open(io.BytesIO(result.image)) as image:
            self.assertEqual(image.size, (2048, 2048))

    def test_cartoon_aspect_ratio_outside_old_limit_rejects(self):
        with self.assertRaisesRegex(NonRetryableError, "^IMAGE_INVALID$"):
            self.submit(source=png(544, 32))
        self.last_session.post.assert_not_called()

    def test_explicit_message_model_survives_current_default_drift(self):
        config = self.config()
        config.providers["seedream"].enabled = True
        config.service.default_model = "gemini-2.5-flash-image"
        model, provider = config.get_model_with_provider(self.message.modelKey)
        self.assertEqual((model.key, provider.type), ("seedream-4-5", "seedream"))
        self.assertEqual(self.message.modelKey, "seedream-4-5")
        self.assertIs(seedream_route(model.key), OLD_SEEDREAM_ROUTE)

    def test_absent_source_policy_snapshot_never_follows_worker_v2_default(self):
        config = self.config()
        config.download.pattern_source_policy = PIXEL_EXACT_V2
        before = self.message.model_dump_json()
        selected = task_config(self.message, config, "seedream")
        self.assertEqual(selected.download.pattern_source_policy, RESIZE_V1)
        self.assertEqual(config.download.pattern_source_policy, PIXEL_EXACT_V2)
        self.assertEqual(self.message.model_dump_json(), before)

    def test_unrelated_alias_is_not_a_provider_factory_type(self):
        generator = ImageGenerator(self.config())
        for key in ("seedream-4-5", "seedream-flash", "seedream-pro", "seedream-5-5", "unrelated"):
            with self.subTest(key=key), self.assertRaisesRegex(NonRetryableError, "unsupported provider type"):
                generator._get_provider_instance(key)

    def test_factory_seedream_adapter_still_rejects_unrelated_model(self):
        for alias in ("gemini-2.5-flash-image", "seedream-5-5", "seedream-flash", "seedream-pro", None):
            with self.subTest(alias=alias), self.assertRaisesRegex(NonRetryableError, "^ROUTE_MISMATCH$"):
                self.submit(model=replace(self.model, key=alias))
            self.last_session.post.assert_not_called()
        with self.assertRaisesRegex(NonRetryableError, "^ROUTE_MISMATCH$"):
            self.submit(model=replace(self.model, req_key="future-remote"))
        self.last_session.post.assert_not_called()

    def test_response_remains_inline_only(self):
        for body in ({"data": [{"url": "https://output.example.test/image.png"}]}, {"data": []}, {"data": [{"b64_json": ""}]}):
            with self.subTest(body=body), self.assertRaisesRegex(NonRetryableError, "^PROVIDER_EMPTY_RESULT$"):
                self.submit(body=body)
        with self.assertRaisesRegex(NonRetryableError, "^PROVIDER_REJECTED$"):
            self.submit(body={"error": {"code": "dummy"}})
        with self.assertRaisesRegex(NonRetryableError, "^PROVIDER_FAILED$"):
            self.submit(body={"data": [{"b64_json": "not-valid-base64!"}]})

    def test_success_result_and_fetch_remain_png_bytes(self):
        job = self.submit()
        self.assertEqual((job.id, job.status), (self.message.taskId, "SUCCEEDED"))
        with Image.open(io.BytesIO(job.image)) as image:
            self.assertEqual((image.format, image.size), ("PNG", (64, 32)))
        self.assertEqual(self.adapter.fetch_result(job, self.model, self.provider, deadline_epoch=time.time() + 60), job.image)

    def test_all_5xx_remain_uncertain_not_rejected_or_retried(self):
        for status in range(500, 600):
            with self.subTest(status=status), self.assertRaisesRegex(NonRetryableError, "^PROVIDER_SUBMIT_UNCERTAIN$") as raised:
                self.submit(status=status)
            self.assertEqual(self.adapter.normalize_error(raised.exception)["code"], "PROVIDER_SUBMIT_UNCERTAIN")
            self.last_session.post.assert_called_once()
            self.last_response.iter_content.assert_not_called()
            self.last_response.close.assert_called_once()
            self.last_session.close.assert_called_once()

    def test_other_http_status_error_semantics_unchanged(self):
        for status, code in ((401, "PROVIDER_AUTH_FAILED"), (403, "PROVIDER_AUTH_FAILED"),
                             (429, "PROVIDER_RATE_LIMITED"), (400, "PROVIDER_REJECTED"),
                             (302, "PROVIDER_REJECTED"), (600, "PROVIDER_REJECTED")):
            with self.subTest(status=status), self.assertRaisesRegex(NonRetryableError, "^" + code + "$"):
                self.submit(status=status)
            self.last_session.post.assert_called_once()

    def test_transport_failures_remain_uncertain_one_shot(self):
        for error in (requests.Timeout("dummy"), requests.ConnectionError("dummy")):
            with self.subTest(error=type(error)), self.assertRaisesRegex(NonRetryableError, "^PROVIDER_SUBMIT_UNCERTAIN$"):
                self.submit(transport=error)
            self.last_session.post.assert_called_once()
            self.last_session.close.assert_called_once()

    def test_legacy_generate_defaults_stay_separate_from_beta_inline_profile(self):
        # Historical tooling defaults to URL output, not the Beta b64 contract.
        with patch.object(self.adapter, "_generate_image_url", return_value="offline-output") as generate, \
             patch.object(self.adapter, "_download_image", return_value=png()):
            legacy_message = self.message.model_copy(update={"promptTemplate": "offline legacy illustration"})
            self.adapter.generate(legacy_message, self.model, self.provider)
        self.assertEqual(generate.call_args.kwargs["size"], "2K")
        self.assertEqual(generate.call_args.kwargs["output_format"], "png")
        self.assertEqual(generate.call_args.kwargs["response_format"], "url")
        self.assertFalse(generate.call_args.kwargs["watermark"])
        self.assertEqual(generate.call_args.kwargs["sequential_image_generation"], "disabled")

    def test_source_and_result_byte_limits_unchanged(self):
        self.adapter._download_config = replace(self.download, max_bytes=10)
        with self.assertRaisesRegex(NonRetryableError, "^IMAGE_TOO_LARGE$"):
            self.submit()
        self.last_session.post.assert_not_called()
        self.adapter._download_config = replace(self.download, max_bytes=200)
        import base64
        body = {"data": [{"b64_json": base64.b64encode(png(512, 512)).decode("ascii")}]}
        with self.assertRaisesRegex(NonRetryableError, "^IMAGE_TOO_LARGE$"):
            self.submit(body=body)
        self.last_session.post.assert_called_once()

    def test_small_source_keeps_normalizer_error_before_aspect_gate(self):
        with self.assertRaisesRegex(NonRetryableError, "^IMAGE_TOO_LARGE$"):
            self.submit(source=png(17, 1))
        self.last_session.post.assert_not_called()

    def test_ledger_claimedexpiry_file_is_byte_for_byte_pinned(self):
        self.assertEqual(hashlib.sha256((ROOT / "app" / "beta_ledger.py").read_bytes()).hexdigest(),
                         "3b9b04d7529c2669f1410b6f717d3f20c470d378d889327f274558de77e068d4")


    def pro(self, **extra):
        model = ModelConfig(PRO_SEEDREAM_ROUTE.alias, "seedream", True, PRO_SEEDREAM_ROUTE.remote_model,
                            {"style_enabled": True, "estimated_cost": "0.30", "currency": "CNY",
                             "window_end": "2026-12-10T00:00:00Z", **extra})
        return model, self.message.model_copy(update={"modelKey": model.key})

    def test_pro_defaults_off_and_versioned_config_rejects_ambiguous_changes(self):
        self.assertFalse(self.config().models[PRO_SEEDREAM_ROUTE.alias].enabled)
        args = dict(TEMP_BETA_ENABLED="true", TEMP_BETA_LOCAL_MODE="true", SEEDREAM_ENABLED="true",
                    ARK_API_KEY=test_ark_value, AI_BETA_DEFAULT_MODEL=PRO_SEEDREAM_ROUTE.alias,
                    SEEDREAM_LEGACY_ENABLED="false", SEEDREAM_PRO_ENABLED="true",
                    SEEDREAM_PRO_WINDOW_END="2026-12-10T00:00:00Z", AI_STYLE_CARTOON_ENABLED="true")
        model, provider = self.config(**args).get_model_with_provider(None)
        self.assertEqual(model.req_key, "doubao-seedream-5-0-pro-260628")
        self.assertEqual(provider.type, "seedream")
        self.assertEqual(model.extra["estimated_cost"], "0.30")
        for changes in (dict(SEEDREAM_PRO_ENABLED="false"), dict(SEEDREAM_LEGACY_ENABLED="true"),
                        dict(SEEDREAM_PRO_WINDOW_END=""), dict(SEEDREAM_PRO_ESTIMATED_COST="0.25")):
            with self.subTest(keys=tuple(changes)), self.assertRaises(ConfigError):
                self.config(**{**args, **changes})

    def test_pro_inline_one_result_matches_ratio_and_preserves_frozen_prompt(self):
        import base64
        model, message = self.pro()
        for sw, sh in ((64, 64), (64, 32), (32, 512), (512, 32)):
            w, h = round(1536 * math.sqrt(sw/sh)), round(1536 * math.sqrt(sh/sw))
            job = self.submit(message=message, model=model, source=png(sw, sh),
                              body={"model":model.req_key, "data":[{"b64_json":base64.b64encode(png(w,h)).decode()}]})
            self.assertEqual(job.status, "SUCCEEDED")
            request = self.last_session.post
            request.assert_called_once()
            self.assertFalse(request.call_args.kwargs["allow_redirects"])
            data = request.call_args.kwargs["json"]
            self.assertEqual(data["model"], model.req_key)
            self.assertEqual(data["prompt"], style_prompt(self.message))
            self.assertTrue(data["image"].startswith("data:image/png;base64,"))
            self.assertEqual((data["size"], data["response_format"], data["sequential_image_generation"], data["stream"]),
                             (f"{w}x{h}", "b64_json", "disabled", False))
            self.assertTrue(921600 <= w*h <= 2610000)

    def test_expired_legacy_never_falls_through_to_pro(self):
        self.now.return_value = datetime(2026,11,24,6,tzinfo=timezone.utc)
        with self.assertRaisesRegex(NonRetryableError, "^PROVIDER_DISABLED$"):
            self.submit()
        self.last_session.post.assert_not_called()
        model, _ = self.pro()
        with self.assertRaisesRegex(NonRetryableError, "^ROUTE_MISMATCH$"):
            self.submit(model=model)
        self.last_session.post.assert_not_called()

    def test_pro_window_rechecked_immediately_before_post(self):
        model, message = self.pro()
        self.now.side_effect = [datetime(2026,12,9,tzinfo=timezone.utc),datetime(2026,12,10,tzinfo=timezone.utc)]
        with self.assertRaisesRegex(NonRetryableError, "^PROVIDER_DISABLED$"):
            self.submit(model=model,message=message)
        self.last_session.post.assert_not_called()

    def test_pro_rejects_bad_windows_estimates_and_unversioned_requests(self):
        for changes in ({"window_end":None},{"window_end":"2026-12-01"},{"window_end":"2026-12-99T00:00:00Z"},
                        {"window_end":"2026-11-01T00:00:00Z"},{"window_end":"2027-01-02T00:00:00+08:00"},
                        {"size":"2K"},{"estimated_cost":"0.01"},{"estimated_cost":"NaN"},{"currency":"USD"}):
            with self.subTest(changes=changes),self.assertRaises(NonRetryableError):
                model,message=self.pro(**changes)
                self.submit(model=model,message=message)
            self.last_session.post.assert_not_called()
        model,message=self.pro()
        for changes in ({"styleKey":None},{"modelKey":None},{"providerKey":None},{"modelKey":"seedream-4-5"}):
            with self.subTest(changes=changes),self.assertRaisesRegex(NonRetryableError, "^ROUTE_MISMATCH$"):
                self.submit(model=model,message=message.model_copy(update=changes))
            self.last_session.post.assert_not_called()

    def test_pro_ambiguous_paid_submit_has_no_automatic_retry(self):
        model,message=self.pro()
        for status, body in ((408,None),(202,None),(502,None),(200,{"data":[]}),
                             (200,{"data":[{"b64_json":"broken"}]}),(200,{"data":[{},{}]}),
                             (200,{"model":"other","data":[{}]}),(200,None)):
            with self.subTest(status=status),self.assertRaisesRegex(NonRetryableError,"^PROVIDER_SUBMIT_UNCERTAIN$"):
                self.submit(model=model,message=message,status=status,body=body)
            self.last_session.post.assert_called_once()
        self.now.return_value=datetime(2026,12,11,tzinfo=timezone.utc)
        with self.assertRaisesRegex(NonRetryableError,"^PROVIDER_DISABLED$"):
            self.submit(model=model,message=message)
        self.last_session.post.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
