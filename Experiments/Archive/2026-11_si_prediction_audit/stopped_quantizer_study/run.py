"""Run the history study through the existing replay and detached-supervision contracts."""

from __future__ import annotations

from Experiments.Protocol_test.sparse_replay import main

# Registration must also happen in spawned workers, before replay resolves protocol names.
from . import protocol


if __name__ == "__main__":
    main()
