
import json
import logging
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Format application logs as JSON records."""

    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if hasattr(record, "environment"):
            log_data["environment"] = record.environment

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data)



def configure_logging(debug: bool = False) -> None:
    """Configure the application logger."""

    logger = logging.getLogger("industrial_ai")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = False

    # Prevent duplicate handlers when the application reloads.
    logger.handlers.clear()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    logger.addHandler(handler)
