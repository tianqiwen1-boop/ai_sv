from __future__ import annotations

import logging
import json
import signal
import threading
import time
import re

import pika
from pika.adapters.blocking_connection import BlockingChannel
from pika.spec import Basic, BasicProperties

from app.errors import PermanentProcessingError, RetryableProcessingError
from app.config import AppConfig

logger = logging.getLogger(__name__)


class RabbitMQConsumer:
    def __init__(self, config: AppConfig, handler: object) -> None:
        self._config = config
        self._stop_event = threading.Event()
        self._connection: pika.BlockingConnection | None = None
        self._channel: BlockingChannel | None = None

        self._handler = handler

    def start(self) -> None:
        signal.signal(signal.SIGINT, self._handle_stop_signal)
        signal.signal(signal.SIGTERM, self._handle_stop_signal)
        if getattr(getattr(self._config, "service", None), "temp_beta_enabled", False):
            threading.Thread(target=self._recover_beta_outbox, name="beta-callback-outbox", daemon=True).start()

        reconnect_interval = self._config.rabbitmq.reconnect_interval_seconds
        while not self._stop_event.is_set():
            try:
                self._connect_and_consume()
            except KeyboardInterrupt:
                logger.info("收到中断信号，准备退出")
                self._stop_event.set()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.error("RabbitMQ 消费异常，%ds 后重连: %s", reconnect_interval, type(exc).__name__)
                time.sleep(reconnect_interval)
            finally:
                self._close()

        logger.info("ai-service 已停止")

    def _recover_beta_outbox(self):
        while not self._stop_event.is_set():
            try:
                self._handler.recover_outbox()
            except Exception:
                logger.error("beta outbox recovery deferred")
            self._stop_event.wait(5)

    def _connect_and_consume(self) -> None:
        mq = self._config.rabbitmq
        credentials = pika.PlainCredentials(mq.username, mq.password)
        params = pika.ConnectionParameters(
            host=mq.host,
            port=mq.port,
            virtual_host=mq.virtual_host,
            credentials=credentials,
            heartbeat=600,
            blocked_connection_timeout=300,
        )
        self._connection = pika.BlockingConnection(params)
        self._channel = self._connection.channel()
        self._channel.basic_qos(prefetch_count=mq.prefetch_count)
        if mq.retry_enabled:
            self._channel.confirm_delivery()

        # 队列由 Java 侧声明；不存在则 fail-fast
        self._channel.queue_declare(queue=mq.queue_name, passive=True)
        logger.info("RabbitMQ 已连接 queue=%s prefetch=%d", mq.queue_name, mq.prefetch_count)

        self._channel.basic_consume(
            queue=mq.queue_name,
            on_message_callback=self._on_message,
            auto_ack=False,
        )
        self._channel.start_consuming()

    def _on_message(
        self,
        channel: BlockingChannel,
        method: Basic.Deliver,
        properties: BasicProperties,
        body: bytes,
    ) -> None:
        delivery_tag = method.delivery_tag
        try:
            identity = json.loads(body.decode("utf-8"))
            task_id = str(identity.get("taskId", ""))
            trace_id = str(identity.get("traceId", ""))
        except Exception:
            task_id = ""
            trace_id = ""
        if getattr(getattr(self._config, "service", None), "temp_beta_enabled", False):
            task_id = re.sub(r"[^A-Za-z0-9_-]", "", task_id)[:100]
            trace_id = re.sub(r"[^A-Za-z0-9_-]", "", trace_id)[:100]
        log_message_id = re.sub(r"[^A-Za-z0-9_-]", "", str(properties.message_id or ""))[:100]
        logger.info(
            "business delivery taskId=%s traceId=%s message_id=%s redelivered=%s delivery_tag=%s",
            task_id,
            trace_id,
            log_message_id,
            getattr(method, "redelivered", False),
            delivery_tag,
        )
        try:
            if getattr(getattr(self._config, "service", None), "temp_beta_enabled", False):
                # Provider calls must not starve RabbitMQ heartbeats. All channel
                # operations remain on this I/O thread; only business I/O is delegated.
                done = threading.Event()
                failures = []
                def process_beta():
                    try:
                        self._handler.handle(body)
                    except Exception as error:
                        failures.append(error)
                    finally:
                        done.set()
                threading.Thread(target=process_beta, name="beta-task", daemon=True).start()
                while not done.wait(0.1):
                    if self._connection:
                        self._connection.process_data_events(time_limit=0)
                if failures:
                    raise failures[0]
            else:
                self._handler.handle(body)
        except RetryableProcessingError as exc:
            self._retry_or_dead_letter(channel, delivery_tag, properties, body, str(exc))
        except PermanentProcessingError as exc:
            self._dead_letter(channel, delivery_tag, properties, body, "PERMANENT", str(exc))
        except Exception as exc:
            logger.error("消息处理未捕获异常 delivery_tag=%s class=%s", delivery_tag, type(exc).__name__)
            # 意外异常（非 handler 内已处理的业务错误），nack 不重入队，
            # 避免重复提交即梦任务。消息丢弃或进入 DLX，由超时扫描兜底。
            channel.basic_nack(delivery_tag=delivery_tag, requeue=False)
        else:
            channel.basic_ack(delivery_tag=delivery_tag)

    def _retry_or_dead_letter(
        self,
        channel: BlockingChannel,
        delivery_tag: int,
        properties: BasicProperties,
        body: bytes,
        reason: str,
    ) -> None:
        mq = self._config.rabbitmq
        if not mq.retry_enabled:
            channel.basic_nack(delivery_tag=delivery_tag, requeue=False)
            return
        attempt = self._retry_attempt(properties)
        if attempt >= mq.retry_max_attempts:
            self._dead_letter(channel, delivery_tag, properties, body, "RETRY_EXHAUSTED", reason)
            return
        headers = self._headers_for(properties, {
            "x-bean-retry-attempt": attempt + 1,
            "x-bean-failure-class": "RETRYABLE",
            "x-bean-failure-reason": reason[:256],
        })
        self._publish_confirm(channel, mq.retry_exchange, mq.retry_routing_key, properties, headers, body)
        channel.basic_ack(delivery_tag=delivery_tag)
        logger.warning("business retry scheduled attempt=%s/%s message_id=%s", attempt + 1, mq.retry_max_attempts, properties.message_id)

    def _dead_letter(
        self,
        channel: BlockingChannel,
        delivery_tag: int,
        properties: BasicProperties,
        body: bytes,
        failure_class: str,
        reason: str,
    ) -> None:
        mq = self._config.rabbitmq
        if not mq.retry_enabled:
            channel.basic_nack(delivery_tag=delivery_tag, requeue=False)
            return
        headers = self._headers_for(properties, {
            "x-bean-failure-class": failure_class,
            "x-bean-failure-reason": reason[:256],
        })
        self._publish_confirm(channel, mq.dead_letter_exchange, mq.dead_letter_routing_key, properties, headers, body)
        channel.basic_ack(delivery_tag=delivery_tag)
        logger.warning("business message dead-lettered class=%s message_id=%s", failure_class, properties.message_id)

    @staticmethod
    def _retry_attempt(properties: BasicProperties) -> int:
        value = (properties.headers or {}).get("x-bean-retry-attempt", 1)
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _headers_for(properties: BasicProperties, additions: dict[str, object]) -> dict[str, object]:
        headers = dict(properties.headers or {})
        headers.setdefault("x-bean-original-message-id", properties.message_id or "")
        headers.update(additions)
        return headers

    @staticmethod
    def _copy_properties(properties: BasicProperties, headers: dict[str, object]) -> BasicProperties:
        return BasicProperties(
            content_type=properties.content_type,
            content_encoding=properties.content_encoding,
            headers=headers,
            delivery_mode=properties.delivery_mode,
            priority=properties.priority,
            correlation_id=properties.correlation_id,
            reply_to=properties.reply_to,
            expiration=properties.expiration,
            message_id=properties.message_id,
            timestamp=properties.timestamp,
            type=properties.type,
            user_id=properties.user_id,
            app_id=properties.app_id,
            cluster_id=properties.cluster_id,
        )

    def _publish_confirm(
        self,
        channel: BlockingChannel,
        exchange: str,
        routing_key: str,
        properties: BasicProperties,
        headers: dict[str, object],
        body: bytes,
    ) -> None:
        channel.basic_publish(
            exchange=exchange,
            routing_key=routing_key,
            body=body,
            properties=self._copy_properties(properties, headers),
            mandatory=True,
        )

    def _handle_stop_signal(self, signum: int, _frame: object) -> None:
        logger.info("收到停止信号 signum=%s", signum)
        self._stop_event.set()
        if self._channel and self._channel.is_open:
            self._channel.stop_consuming()

    def _close(self) -> None:
        if self._channel and self._channel.is_open:
            self._channel.close()
        if self._connection and self._connection.is_open:
            self._connection.close()
        self._channel = None
        self._connection = None
