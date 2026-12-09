"""Rarebit: calibrated cell typing from raw counts with donor-held-out ensembles of NB-CVAEs and MLPs.

Entry points: the rarebit command (rarebit.cli), and from Python rarebit.train (one configuration, as rarebit
train does), rarebit.prepare.prepare_dataset, rarebit.library.select_library, rarebit.release.certify,
rarebit.bundle (saved models and typing new cells) and rarebit.neighbors.vote.

Errors a user can fix (bad input, options or run folders) derive from rarebit.RarebitError (rarebit.errors).
Progress records go to the "rarebit" logger, quiet from Python unless rarebit.configure_logging() is called.

Versions up to 1.1.0 were developed under the name nbcvae (see CHANGELOG.md).
"""

from rarebit.errors import InputError, MismatchError, MissingInputError, RarebitError, RunExistsError  # noqa: F401
from rarebit.logs import configure_logging  # noqa: F401

__version__ = "1.2.0.dev0"


def train(dataset_contract, output_dir, **options):
    """Train one configuration, as rarebit train does, and return the run folder.

    options are the command's options with underscores for dashes, for example epochs=30, device="cpu",
    no_stress=True, withheld_class="T cell", member_override=["supervised_weight=3"] or resume=True. An unknown
    option is an InputError. Progress goes to the "rarebit" logger: rarebit.configure_logging() prints it.
    """
    from rarebit.harness import train as _train

    return _train(dataset_contract, output_dir, **options)
