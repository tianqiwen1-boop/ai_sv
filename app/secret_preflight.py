"""Non-consuming runtime-secret preflight for the AI worker.

This module deliberately validates only configuration and authentication paths.
It never instantiates the message consumer, publishes/consumes a message, calls
an image provider, or writes to object storage.
"""
from __future__ import annotations

import json
import sys
from typing import Callable

import pika

from app.config import AppConfig, ConfigError, _SECRET_FILE_NAMES, load_config


def _rabbitmq_probe(config: AppConfig) -> None:
    """Authenticate and passively check the declared queue without consuming."""
    rabbit = config.rabbitmq
    connection = pika.BlockingConnection(
        pika.ConnectionParameters(
            host=rabbit.host,
            port=rabbit.port,
            virtual_host=rabbit.virtual_host,
            credentials=pika.PlainCredentials(rabbit.username, rabbit.password),
            heartbeat=30,
            blocked_connection_timeout=15,
            socket_timeout=15,
        )
    )
    try:
        channel = connection.channel()
        try:
            channel.queue_declare(queue=rabbit.queue_name, passive=True)
        finally:
            if channel.is_open:
                channel.close()
    finally:
        if connection.is_open:
            connection.close()


def run_preflight(
    config_loader: Callable[[], AppConfig] = load_config,
    rabbitmq_probe: Callable[[AppConfig], None] = _rabbitmq_probe,
) -> tuple[int, dict[str, object]]:
    """Run a bounded diagnostic and return only non-sensitive status fields."""
    try:
        config = config_loader()
        # `load_config` resolves every configured secret reference.  Its file
        # loader rejects a secret environment variable when BEAN_SECRET_DIR is
        # active, so this assertion is an explicit, reportable contract check.
        import os

        present_secret_env_names = sorted(
            name for name in _SECRET_FILE_NAMES if os.environ.get(name) is not None
        )
        if present_secret_env_names:
            return 2, {
                "status": "FAILED_SECRET_ENV_PRESENT",
                "secret_env_count": len(present_secret_env_names),
            }
        rabbitmq_probe(config)
        return 0, {
            "status": "PASSED",
            "secret_file_loading": "PASSED",
            "config_construction": "PASSED",
            "mysql_connection": "NOT_REQUIRED",
            "rabbitmq_connection": "PASSED",
            "object_storage_configuration": "PASSED",
            "rabbitmq_consumers_created": 0,
            "messages_published": 0,
            "messages_consumed": 0,
            "provider_calls": 0,
            "secret_env_count": 0,
        }
    except ConfigError:
        return 2, {"status": "FAILED_CONFIG"}
    except pika.exceptions.AMQPError:
        return 3, {"status": "FAILED_RABBITMQ"}
    except OSError:
        return 4, {"status": "FAILED_NETWORK"}
    except Exception:
        return 5, {"status": "FAILED_UNEXPECTED"}


def main() -> None:
    exit_code, result = run_preflight()
    print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
