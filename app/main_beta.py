"""Fail-closed CPU beta entrypoint. Never loads historical .env or research modules."""
from __future__ import annotations

import logging
import os

from app.callback import BackendCallbackClient
from app.config import load_config
from app.consumer import RabbitMQConsumer
from app.errors import ConfigError
from app.generator import ImageGenerator
from app.logging_config import setup_logging
from app.storage import ImageStorage
from app.temp_beta import TempBetaHandler


def main():
    if os.environ.get("BEAN_REPLAY_OUTPUT_ROOT"):
        raise ConfigError("Historical replay output configuration is forbidden for the beta worker")
    config = load_config(os.environ.get("AI_SERVICE_CONFIG", "config/config.beta.yaml"))
    if not config.service.temp_beta_enabled:
        raise ConfigError("TEMP_BETA_ENABLED must be true before starting beta worker")
    setup_logging(config.service.log_level)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("boto3").setLevel(logging.WARNING)
    handler = TempBetaHandler(
        ImageGenerator(config),
        ImageStorage(config.storage),
        BackendCallbackClient(config.service),
    )
    RabbitMQConsumer(config, handler).start()


if __name__ == "__main__":
    main()
