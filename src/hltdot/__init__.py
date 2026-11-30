"""HLT-DOT client: the model generates locally, the server reads and stores it.

The command-line tool lives in hltdot.client; run it as `hltdot` or
`python -m hltdot`. Importing this package alone loads nothing heavy.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hltdot")
except PackageNotFoundError:        # running from a source tree that was never installed
    __version__ = "0.0.0"
