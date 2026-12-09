"""Errors a user can fix: input, options, settings or run folders that cannot be used as given.

The rarebit command prints their message and stops without a traceback; any other error is a bug and keeps its
traceback. Each class also derives from ValueError, FileExistsError or FileNotFoundError, so code that catches those
still catches these.
"""


class RarebitError(Exception):
    """Base class of the errors a user can fix."""


class InputError(RarebitError, ValueError):
    """Data, a dataset contract, predictions, an option or a setting that cannot be used as given."""


class MismatchError(RarebitError, ValueError):
    """Inputs that must agree do not: the runs of one library, a resumed run and its settings, a saved model and its
    files, or counts and their checksum."""


class RunExistsError(RarebitError, FileExistsError):
    """The output folder already holds a run: pass --resume to continue it, or choose another folder."""


class MissingInputError(RarebitError, FileNotFoundError):
    """A run fold, member folder, saved model or other input is not where it should be."""
