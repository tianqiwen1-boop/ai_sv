from __future__ import annotations

import logging
import os
import re
import math
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.errors import ConfigError, NonRetryableError
from app.seedream_routes import OLD_SEEDREAM_ROUTE, seedream_route, require_window

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")

# These names are deliberately finite.  When BEAN_SECRET_DIR is configured,
# values for them must originate from individual files, never from process
# environment variables (which would remain visible in container metadata).
_SECRET_FILE_NAMES = {
    "AI_CALLBACK_TOKEN": "ai_callback_token",
    "RABBITMQ_PASSWORD": "rabbitmq_password",
    "S3_ACCESS_KEY": "storage_access_key",
    "S3_SECRET_KEY": "storage_secret_key",
    "VOLC_ACCESS_KEY_ID": "volc_access_key_id",
    "VOLC_SECRET_ACCESS_KEY": "volc_secret_access_key",
    "ARK_API_KEY": "ark_api_key",
    "HUNYUAN_IMAGE_API_KEY": "hunyuan_image_api_key",
    "GEMINI_API_KEY": "gemini_api_key",
    "RETRO_DIFFUSION_API_KEY": "retrodiffusion_api_key",
}


@dataclass
class ServiceConfig:
    name: str
    log_level: str
    callback_url: str
    callback_token: str
    callback_timeout_seconds: int
    callback_max_retries: int
    callback_retry_interval_seconds: int
    default_model: str
    refined_test_failure_injection_enabled: bool = False
    overseas_provider_enabled: bool = False
    overseas_fallback_enabled: bool = False
    temp_beta_enabled: bool = False
    temp_beta_local_mode: bool = False
    temp_beta_ledger_path: str = "runtime/temp-beta.sqlite3"
    temp_beta_pattern_preview_enabled: bool = False
    temp_beta_pattern_long_axis: int = 40
    temp_beta_pattern_timeout_seconds: int = 20
    task_timeout_seconds: int = 900
    temp_beta_pattern_engine: str = "JAVA_STABLE_V1"
    temp_beta_background_removal_enabled: bool = False
    temp_beta_background_removal_timeout_seconds: float = 25
    temp_beta_background_removal_cost_cny: str = "0.02"


@dataclass
class RabbitMQConfig:
    host: str
    port: int
    virtual_host: str
    username: str
    password: str
    queue_name: str
    prefetch_count: int
    reconnect_interval_seconds: int
    retry_enabled: bool = False
    retry_max_attempts: int = 3
    retry_exchange: str = ""
    retry_routing_key: str = ""
    dead_letter_exchange: str = ""
    dead_letter_routing_key: str = ""


@dataclass
class StorageConfig:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    region: str
    public_base_url: str
    key_prefix: str
    path_style_access: bool
    url_include_bucket: bool
    upload_max_retries: int
    upload_retry_interval_seconds: int
    presign_ttl_seconds: int = 3600


@dataclass
class DownloadConfig:
    max_retries: int
    retry_interval_seconds: int
    timeout_seconds: int
    allowed_source_hosts: list[str] = field(default_factory=list)
    allowed_result_hosts: list[str] = field(default_factory=list)
    max_bytes: int = 10485760
    max_pixels: int = 25000000
    max_dimension: int = 2048
    # Capability ceiling only; a queued task without its own snapshot always uses V1.
    pattern_source_policy: str = "PATTERN_SOURCE_RESIZE_V1"


@dataclass
class ProviderConfig:
    name: str
    type: str
    base_url: str = ""
    api_key: str = ""
    api_secret: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class ModelConfig:
    key: str
    provider: str
    enabled: bool
    req_key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def provider_poll_settings(model: ModelConfig) -> tuple[float, float]:
    """Finite polling budget; the absolute task deadline can only shorten it."""
    values = []
    for name, default in (("timeout_seconds", 300), ("poll_interval_seconds", 2)):
        raw = model.extra.get(name, default)
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
        if isinstance(raw, bool) or not math.isfinite(value) or value <= 0:
            raise NonRetryableError("PROVIDER_UNAVAILABLE")
        values.append(value)
    # Same finite 24h ceiling as the task contract, including callers without it.
    return min(86400.0, max(1.0, values[0])), min(10.0, max(0.1, values[1]))


@dataclass
class AppConfig:
    service: ServiceConfig
    rabbitmq: RabbitMQConfig
    storage: StorageConfig
    download: DownloadConfig
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]

    def get_model(self, model_key: str | None) -> ModelConfig:
        key = (model_key or "").strip() or self.service.default_model
        model = self.models.get(key)
        if model is None:
            raise NonRetryableError(f"modelKey 不存在: {key}")
        if not model.enabled:
            raise NonRetryableError(f"modelKey 已禁用: {key}")
        return model

    def get_model_with_provider(self, model_key: str | None) -> tuple[ModelConfig, ProviderConfig]:
        model = self.get_model(model_key)
        provider = self.providers.get(model.provider)
        if provider is None:
            raise NonRetryableError(f"provider 不存在: {model.provider}")
        if provider.type in {"gemini", "retrodiffusion"} and not self.service.overseas_provider_enabled:
            raise NonRetryableError("OVERSEAS_PROVIDER_DISABLED")
        if not provider.enabled:
            raise NonRetryableError("PROVIDER_DISABLED")
        return model, provider


def _read_secret_file_values() -> dict[str, str]:
    secret_dir = os.environ.get("BEAN_SECRET_DIR", "").strip()
    if not secret_dir:
        return {}

    configured_root = Path(secret_dir)
    try:
        root_lstat = configured_root.lstat()
    except OSError as exc:
        raise ConfigError("BEAN_SECRET_DIR is not a safe directory") from exc
    if stat.S_ISLNK(root_lstat.st_mode) or not stat.S_ISDIR(root_lstat.st_mode):
        raise ConfigError("BEAN_SECRET_DIR is not a safe directory")
    if os.name == "posix":
        if root_lstat.st_mode & 0o077:
            raise ConfigError("BEAN_SECRET_DIR permissions are too broad")
        if root_lstat.st_uid != os.geteuid():
            raise ConfigError("BEAN_SECRET_DIR owner does not match the worker")
    try:
        root = configured_root.resolve(strict=True)
    except OSError as exc:
        raise ConfigError("BEAN_SECRET_DIR is not a safe directory") from exc

    values: dict[str, str] = {}
    for env_name, file_name in _SECRET_FILE_NAMES.items():
        if os.environ.get(env_name) is not None:
            raise ConfigError(f"Secret environment variable is forbidden when BEAN_SECRET_DIR is set: {env_name}")
        path = root / file_name
        try:
            file_lstat = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ConfigError(f"Secret file is not a safe regular file: {file_name}") from exc
        if stat.S_ISLNK(file_lstat.st_mode) or not stat.S_ISREG(file_lstat.st_mode):
            raise ConfigError(f"Secret file is not a safe regular file: {file_name}")
        try:
            if path.resolve(strict=True).parent != root:
                raise ConfigError(f"Secret file escapes configured directory: {file_name}")
        except OSError as exc:
            raise ConfigError(f"Secret file is not a safe regular file: {file_name}") from exc
        if os.name == "posix":
            if file_lstat.st_mode & 0o077:
                raise ConfigError(f"Secret file permissions are too broad: {file_name}")
            if file_lstat.st_uid != os.geteuid():
                raise ConfigError(f"Secret file owner does not match the worker: {file_name}")

        flags = os.O_RDONLY
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
            try:
                opened = os.fstat(descriptor)
                if not stat.S_ISREG(opened.st_mode):
                    raise ConfigError(f"Secret file is not a safe regular file: {file_name}")
                if (opened.st_dev, opened.st_ino) != (file_lstat.st_dev, file_lstat.st_ino):
                    raise ConfigError(f"Secret file changed during validation: {file_name}")
                raw = os.read(descriptor, 1_048_577)
            finally:
                os.close(descriptor)
        except ConfigError:
            raise
        except OSError as exc:
            raise ConfigError(f"Secret file cannot be read safely: {file_name}") from exc
        if len(raw) > 1_048_576:
            raise ConfigError(f"Secret file is unexpectedly large: {file_name}")
        try:
            values[env_name] = raw.decode("utf-8", errors="strict").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise ConfigError(f"Secret file is not valid UTF-8: {file_name}") from exc
        if not values[env_name]:
            raise ConfigError(f"Secret file is empty: {file_name}")
    return values


def _substitute_env(value: str, secret_values: dict[str, str]) -> str:
    def replacer(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)
        env_val = secret_values.get(var_name)
        if env_val is None:
            env_val = os.environ.get(var_name)
        if env_val is not None and env_val != "":
            return env_val
        if default is not None:
            return default
        raise ConfigError(f"缺少环境变量: {var_name}")

    if not isinstance(value, str):
        return value
    return _ENV_PATTERN.sub(replacer, value)


def _resolve_values(data: Any, secret_values: dict[str, str]) -> Any:
    if isinstance(data, dict):
        return {k: _resolve_values(v, secret_values) for k, v in data.items()}
    if isinstance(data, list):
        return [_resolve_values(item, secret_values) for item in data]
    if isinstance(data, str):
        return _substitute_env(data, secret_values)
    return data


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _credential_fields(source: dict[str, Any], *names: str, strip: bool = False) -> dict[str, str]:
    """Copy only the explicitly requested fields. A YAML null must never become 'None'."""
    values = {name: "" if source.get(name) is None else str(source[name]) for name in names}
    return {name: value.strip() for name, value in values.items()} if strip else values


def load_config(config_path: str | None = None) -> AppConfig:
    path = Path(config_path or os.environ.get("AI_SERVICE_CONFIG", "config/config.yaml"))
    if not path.is_file():
        raise ConfigError(f"配置文件不存在: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data = _resolve_values(raw, _read_secret_file_values())

    service_raw = data.get("service") or {}
    rabbit_raw = data.get("rabbitmq") or {}
    storage_raw = data.get("storage") or {}
    download_raw = data.get("download") or {}
    providers_raw = data.get("providers") or {}
    models_raw = data.get("models") or {}
    if isinstance(service_raw.get("temp_beta_background_removal_timeout_seconds"), bool):
        raise ConfigError("domestic matting timeout must be numeric seconds, not a boolean")

    service = ServiceConfig(
        name=str(service_raw.get("name", "ai-service")),
        log_level=str(service_raw.get("log_level", "INFO")),
        callback_url=str(service_raw.get("callback_url", "")).strip(),
        **_credential_fields(service_raw, "callback_token", strip=True),
        callback_timeout_seconds=int(service_raw.get("callback_timeout_seconds", 15)),
        callback_max_retries=int(service_raw.get("callback_max_retries", 3)),
        callback_retry_interval_seconds=int(service_raw.get("callback_retry_interval_seconds", 3)),
        default_model=str(service_raw.get("default_model", "jimeng-t2i-v40")),
        refined_test_failure_injection_enabled=_as_bool(service_raw.get("refined_test_failure_injection_enabled"), False),
        overseas_provider_enabled=_as_bool(service_raw.get("overseas_provider_enabled"), False),
        overseas_fallback_enabled=_as_bool(service_raw.get("overseas_fallback_enabled"), False),
        temp_beta_enabled=_as_bool(service_raw.get("temp_beta_enabled"), False),
        temp_beta_local_mode=_as_bool(service_raw.get("temp_beta_local_mode"), False),
        temp_beta_ledger_path=str(service_raw.get("temp_beta_ledger_path", "runtime/temp-beta.sqlite3")),
        temp_beta_pattern_preview_enabled=_as_bool(
            service_raw.get("temp_beta_pattern_preview_enabled"),
            False,
        ),
        temp_beta_pattern_long_axis=int(
            service_raw.get("temp_beta_pattern_long_axis", 40)
        ),
        temp_beta_pattern_timeout_seconds=int(
            service_raw.get("temp_beta_pattern_timeout_seconds", 20)
        ),
        temp_beta_pattern_engine=str(service_raw.get("temp_beta_pattern_engine", "JAVA_STABLE_V1")),
        task_timeout_seconds=int(service_raw.get("task_timeout_seconds", 900)),
        temp_beta_background_removal_enabled=_as_bool(service_raw.get("temp_beta_background_removal_enabled"), False),
        temp_beta_background_removal_timeout_seconds=float(service_raw.get("temp_beta_background_removal_timeout_seconds", 25)),
        temp_beta_background_removal_cost_cny=str(service_raw.get("temp_beta_background_removal_cost_cny", "0.02")),
    )
    rabbitmq = RabbitMQConfig(
        host=str(rabbit_raw.get("host", "localhost")),
        port=int(rabbit_raw.get("port", 5672)),
        virtual_host=str(rabbit_raw.get("virtual_host", "/")),
        username=str(rabbit_raw.get("username", "guest")),
        **_credential_fields(rabbit_raw, "password"),
        queue_name=str(rabbit_raw.get("queue_name", "ai.generate.request")),
        prefetch_count=int(rabbit_raw.get("prefetch_count", 1)),
        reconnect_interval_seconds=int(rabbit_raw.get("reconnect_interval_seconds", 5)),
        retry_enabled=_as_bool(rabbit_raw.get("retry_enabled"), False),
        retry_max_attempts=int(rabbit_raw.get("retry_max_attempts", 3)),
        retry_exchange=str(rabbit_raw.get("retry_exchange", "")).strip(),
        retry_routing_key=str(rabbit_raw.get("retry_routing_key", "")).strip(),
        dead_letter_exchange=str(rabbit_raw.get("dead_letter_exchange", "")).strip(),
        dead_letter_routing_key=str(rabbit_raw.get("dead_letter_routing_key", "")).strip(),
    )
    storage = StorageConfig(
        endpoint=str(storage_raw.get("endpoint", "")).strip(),
        **_credential_fields(storage_raw, "access_key", "secret_key", strip=True),
        bucket=str(storage_raw.get("bucket", "")).strip(),
        region=str(storage_raw.get("region", "ap-guangzhou")),
        public_base_url=str(storage_raw.get("public_base_url", "")).rstrip("/"),
        key_prefix=str(storage_raw.get("key_prefix", "ai-results/")).strip() or "ai-results/",
        path_style_access=_as_bool(storage_raw.get("path_style_access"), False),
        url_include_bucket=_as_bool(storage_raw.get("url_include_bucket"), False),
        upload_max_retries=int(storage_raw.get("upload_max_retries", 3)),
        upload_retry_interval_seconds=int(storage_raw.get("upload_retry_interval_seconds", 2)),
        presign_ttl_seconds=int(storage_raw.get("presign_ttl_seconds", 3600)),
    )
    download = DownloadConfig(
        max_retries=int(download_raw.get("max_retries", 3)),
        retry_interval_seconds=int(download_raw.get("retry_interval_seconds", 2)),
        timeout_seconds=int(download_raw.get("timeout_seconds", 60)),
        allowed_source_hosts=[x.strip().lower() for x in str(download_raw.get("allowed_source_hosts", "")).split(",") if x.strip()],
        allowed_result_hosts=[x.strip().lower() for x in str(download_raw.get("allowed_result_hosts", "")).split(",") if x.strip()],
        max_bytes=int(download_raw.get("max_bytes", 10485760)),
        max_pixels=int(download_raw.get("max_pixels", 25000000)),
        max_dimension=int(download_raw.get("max_dimension", 2048)),
        pattern_source_policy=str(download_raw.get("pattern_source_policy", "PATTERN_SOURCE_RESIZE_V1")),
    )

    providers: dict[str, ProviderConfig] = {}
    for key, prov_raw in providers_raw.items():
        if not isinstance(prov_raw, dict):
            continue
        providers[key] = ProviderConfig(
            name=key,
            type=str(prov_raw.get("type", "")),
            base_url=str(prov_raw.get("base_url", "")),
            **_credential_fields(prov_raw, "api_key", "api_secret"),
            extra=dict(prov_raw.get("extra") or {}),
            enabled=_as_bool(prov_raw.get("enabled"), True),
        )

    models: dict[str, ModelConfig] = {}
    for key, model_raw in models_raw.items():
        if not isinstance(model_raw, dict):
            continue
        models[key] = ModelConfig(
            key=key,
            provider=str(model_raw.get("provider", "")),
            enabled=_as_bool(model_raw.get("enabled"), True),
            req_key=str(model_raw.get("req_key", "")),
            extra=dict(model_raw.get("extra") or {}),
        )

    config = AppConfig(
        service=service,
        rabbitmq=rabbitmq,
        storage=storage,
        download=download,
        providers=providers,
        models=models,
    )
    validate_config(config)
    return config


def validate_config(config: AppConfig) -> None:
    missing: list[str] = []
    if config.download.pattern_source_policy not in {
        "PATTERN_SOURCE_RESIZE_V1", "PATTERN_SOURCE_PIXEL_EXACT_V2"
    }:
        missing.append("unsupported pattern_source_policy")
    from app.domestic_background import validate_settings as validate_background_settings
    validate_background_settings(config)
    if config.service.temp_beta_enabled:
        from urllib.parse import urlparse
        if not config.service.temp_beta_local_mode:
            if urlparse(config.service.callback_url).scheme != "https":
                missing.append("temp beta requires HTTPS callback")
            if not config.download.allowed_source_hosts:
                missing.append("temp beta requires exact source host allowlist")
            if any(
                provider.enabled and provider.type == "jimeng"
                for provider in config.providers.values()
            ) and not config.download.allowed_result_hosts:
                missing.append("temp beta requires exact result host allowlist")
            if any(p.enabled and p.type == "mock" for p in config.providers.values()):
                missing.append("mock provider requires explicit local mode")
        if config.download.max_dimension < 256 or config.download.max_dimension > 4096:
            missing.append("temp beta max_dimension must be 256..4096")
        for provider in config.providers.values():
            if not provider.enabled:
                continue
            if provider.type in {"jimeng", "seedream", "gemini", "retrodiffusion"} and not provider.api_key:
                missing.append(f"enabled {provider.name} requires server secret")
            if provider.type == "retrodiffusion":
                if (provider.base_url or "https://api.retrodiffusion.ai/v2").rstrip("/") != "https://api.retrodiffusion.ai/v2":
                    missing.append("enabled retrodiffusion requires exact official V2 endpoint")
                retro_model = config.models.get("rd-pro-pixelate")
                if (retro_model is None or not retro_model.enabled
                        or retro_model.provider != provider.name
                        or retro_model.req_key != "rd_pro__pixelate"):
                    missing.append("enabled retrodiffusion requires fixed rd-pro-pixelate model route")
                else:
                    try:
                        cost = float(retro_model.extra.get("estimated_cost"))
                        if not math.isfinite(cost) or cost < 0 or retro_model.extra.get("currency") != "USD":
                            raise ValueError()
                    except (TypeError, ValueError):
                        missing.append("RETRO_DIFFUSION_ESTIMATED_COST requires a non-negative USD estimate")
                for enabled_model in config.models.values():
                    if enabled_model.provider != provider.name or not enabled_model.enabled:
                        continue
                    expected_remote = {"rd-pro-pixelate": "rd_pro__pixelate", "rd-plus-retro": "rd_plus__retro"}.get(enabled_model.key)
                    if (expected_remote is None or enabled_model.req_key != expected_remote
                            or enabled_model.extra.get("remote_model", expected_remote) != expected_remote):
                        missing.append("enabled retrodiffusion model must use a fixed Beta style route")
                    try:
                        cost = float(enabled_model.extra.get("estimated_cost"))
                        if not math.isfinite(cost) or cost < 0 or enabled_model.extra.get("currency") != "USD":
                            raise ValueError()
                    except (TypeError, ValueError):
                        missing.append("enabled retrodiffusion style requires a non-negative USD estimate")
            if provider.type == "jimeng" and not provider.api_secret:
                missing.append("enabled jimeng requires server secret AK and SK")
            if provider.type == "seedream" and (
                provider.base_url or OLD_SEEDREAM_ROUTE.base_url
            ).rstrip("/") != OLD_SEEDREAM_ROUTE.base_url:
                missing.append("enabled seedream requires exact official Ark endpoint")
            if provider.type == "seedream":
                routes = [m for m in config.models.values() if m.provider == provider.name and m.enabled]
                if len(routes) != 1:
                    missing.append("enabled seedream requires exactly one versioned model")
                for selected in routes:
                    try:
                        route = seedream_route(selected.key)
                        if (selected.req_key != route.remote_model
                                or selected.extra.get("remote_model", route.remote_model) != route.remote_model):
                            raise NonRetryableError("ROUTE_MISMATCH")
                        require_window(route, selected.extra)
                    except NonRetryableError:
                        missing.append("enabled seedream requires a fixed model, valid cost and active UTC window")
            for model in config.models.values():
                if model.provider == provider.name and model.enabled and provider.type in {"jimeng", "retrodiffusion"}:
                    try:
                        provider_poll_settings(model)
                    except NonRetryableError:
                        missing.append(f"enabled asynchronous model {model.key} requires finite positive polling settings")
                if model.provider == provider.name and model.enabled and provider.type in {"jimeng", "seedream"}:
                    try:
                        cost = float(model.extra.get("estimated_cost"))
                        if cost < 0 or not math.isfinite(cost):
                            raise ValueError()
                    except (ValueError, TypeError):
                        cost_name = (
                            "JIMENG_ESTIMATED_COST"
                            if provider.type == "jimeng"
                            else "SEEDREAM_ESTIMATED_COST"
                        )
                        missing.append(
                            f"{cost_name} requires verified non-negative contract estimate"
                        )
        if config.service.log_level.upper() not in {"INFO", "WARNING", "ERROR", "CRITICAL"}:
            missing.append("temp beta forbids verbose SDK debug logging")
        if config.service.temp_beta_pattern_long_axis not in {32, 40, 48}:
            missing.append("temp beta pattern long axis must be one of 32, 40, 48")
        if not 1 <= config.service.temp_beta_pattern_timeout_seconds <= 60:
            missing.append("temp beta pattern timeout must be 1..60 seconds")
        if config.service.temp_beta_pattern_engine != "JAVA_STABLE_V1":
            missing.append("temp beta pattern engine must be JAVA_STABLE_V1; legacy Python engines are unavailable")
        if config.service.temp_beta_pattern_preview_enabled:
            from app.pattern_compiler import compiler_endpoint, PatternCompileUnavailable
            try:
                compiler_endpoint(config.service, "config-preflight")
            except PatternCompileUnavailable:
                missing.append("temp beta Java compiler requires the exact task callback origin/path")
        if not 1 <= config.service.task_timeout_seconds <= 86400:
            missing.append("temp beta task timeout must be 1..86400 seconds")
        if not (1 <= config.download.timeout_seconds <= 20 and 1 <= config.service.callback_timeout_seconds <= 5
                and 1 <= config.service.callback_max_retries <= 2 and 1 <= config.storage.upload_max_retries <= 2):
            missing.append("temp beta network timeouts/retries exceed lease contract")
        default_model = config.models.get(config.service.default_model)
        if default_model is None:
            missing.append(f"temp beta default_model does not exist: {config.service.default_model}")
        elif not default_model.enabled:
            missing.append(f"temp beta default_model is disabled: {default_model.key}")
        else:
            default_provider = config.providers.get(default_model.provider)
            if default_provider is None:
                missing.append(f"temp beta default provider does not exist: {default_model.provider}")
            elif not default_provider.enabled:
                missing.append(f"temp beta default provider is disabled: {default_provider.name}")
            elif default_provider.type not in {"jimeng", "seedream", "gemini", "retrodiffusion", "mock"}:
                missing.append(f"temp beta default provider type is unsupported: {default_provider.type}")
            elif default_provider.type == "mock" and not config.service.temp_beta_local_mode:
                missing.append("temp beta mock default requires explicit local mode")
        if not config.service.temp_beta_local_mode and not any(
            provider.enabled and provider.type in {"jimeng", "seedream", "gemini", "retrodiffusion"}
            for provider in config.providers.values()
        ):
            missing.append("temp beta requires at least one enabled production provider")
    replay_local = bool(os.environ.get("BEAN_REPLAY_OUTPUT_ROOT"))
    if not config.service.callback_url:
        missing.append("service.callback_url / CALLBACK_URL")
    if not config.service.callback_token:
        missing.append("service.callback_token / AI_CALLBACK_TOKEN")
    if not replay_local and not config.storage.access_key:
        missing.append("storage.access_key / S3_ACCESS_KEY")
    if not replay_local and not config.storage.secret_key:
        missing.append("storage.secret_key / S3_SECRET_KEY")
    if not replay_local and not config.storage.bucket:
        missing.append("storage.bucket / S3_BUCKET")
    if not replay_local and not config.storage.public_base_url:
        missing.append("storage.public_base_url / S3_PUBLIC_BASE_URL")
    if not config.providers:
        missing.append("providers（至少配置一个 provider）")
    if not config.models:
        missing.append("models（至少配置一个模型）")
    if config.service.default_model not in config.models:
        missing.append(f"default_model 未配置: {config.service.default_model}")

    if config.rabbitmq.retry_enabled:
        if config.rabbitmq.retry_max_attempts < 2:
            missing.append("rabbitmq.retry_max_attempts must be >= 2 when retry_enabled")
        for value, label in (
            (config.rabbitmq.retry_exchange, "rabbitmq.retry_exchange"),
            (config.rabbitmq.retry_routing_key, "rabbitmq.retry_routing_key"),
            (config.rabbitmq.dead_letter_exchange, "rabbitmq.dead_letter_exchange"),
            (config.rabbitmq.dead_letter_routing_key, "rabbitmq.dead_letter_routing_key"),
        ):
            if not value:
                missing.append(label)

    for model in config.models.values():
        if model.provider not in config.providers:
            missing.append(f"模型 {model.key} 引用的 provider 不存在: {model.provider}")

    if missing:
        raise ConfigError("配置校验失败: " + ", ".join(missing))

    logging.getLogger(__name__).debug(
        "配置校验通过，已加载 %d 个 provider、%d 个模型",
        len(config.providers),
        len(config.models),
    )
