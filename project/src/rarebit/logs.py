"""Progress records. Rarebit writes them to the "rarebit" logger at level INFO: the command line prints them to standard
output, one per line, and from Python configure_logging() does the same (or configure the logging module as you
like). Without either, calls from Python are quiet.
"""

import json
import logging

LOGGER = logging.getLogger("rarebit")


def log(event, **fields):
    """One progress record, as a JSON line: {"event": event, ...fields}."""
    LOGGER.info(json.dumps(dict(event=event, **fields)))


class _Stdout(logging.Handler):
    """Prints each record to the standard output of the moment (sys.stdout may be replaced, as pytest does)."""

    def emit(self, record):
        try:
            print(self.format(record), flush=True)
        except Exception:  # noqa: BLE001 - logging reports handler errors itself
            self.handleError(record)


def configure_logging(level=logging.INFO):
    """Print rarebit's progress records to standard output, as the command line does. Does nothing when the rarebit
    logger already has a handler (yours, or one added by an earlier call)."""
    if LOGGER.handlers:
        return
    LOGGER.addHandler(_Stdout())
    LOGGER.setLevel(level)
    LOGGER.propagate = False
