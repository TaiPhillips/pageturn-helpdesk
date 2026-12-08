"""Defence in depth for token safety (plan section 4, point 3).

The backend never logs a token on purpose. This filter makes sure an accident (an exception message, a debug print
routed through logging) cannot write one either: anything that looks like a Modal token id or secret is masked.
"""

import logging
import re

_TOKEN = re.compile(r"\b(a[ks])-[A-Za-z0-9_-]{6,}")


def redact(text: str) -> str:
    return _TOKEN.sub(lambda m: f"{m.group(1)}-<redacted>", text)


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def install() -> None:
    """Attach the filter to every handler of the root logger (call once at start-up)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in root.handlers:
        if not any(isinstance(f, RedactFilter) for f in h.filters):
            h.addFilter(RedactFilter())
