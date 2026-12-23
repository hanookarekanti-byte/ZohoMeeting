import re
from collections.abc import Mapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import sys


_WINDOWS_PATH = re.compile(
    r"(?i)(?<![A-Z0-9])(?:[A-Z]:[\\/]|\\\\)[^\s\"'<>|,;]+"
)
_POSIX_PATH = re.compile(
    r"(?<![:\w/])/(?!/)[^\s\"'<>|,;]+"
)


def sanitize_log_text(value: object) -> str:
    text = str(value)
    text = _WINDOWS_PATH.sub("[worker-local-path]", text)
    return _POSIX_PATH.sub("[worker-local-path]", text)


def sanitize_log_value(value):
    if isinstance(value, str):
        return sanitize_log_text(value)
    if isinstance(value, Mapping):
        return {
            sanitize_log_text(key) if isinstance(key, str) else key:
            sanitize_log_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_log_value(item) for item in value]
    return value


class _SanitizedTextIO:
    def __init__(self, stream):
        self.stream = stream

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")

    def write(self, text):
        self.stream.write(sanitize_log_text(text))
        return len(text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


@contextmanager
def sanitized_console_output():
    with redirect_stdout(_SanitizedTextIO(sys.stdout)):
        with redirect_stderr(_SanitizedTextIO(sys.stderr)):
            yield
