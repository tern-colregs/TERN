"""What the scripts of this folder share: the package of this repository and the run they work on.

The run is the one of the command 'tern experiments --run NAME' (environment variable TERN_RUN, default 'default').
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:                      # the package of this repository, also when it is not installed
    sys.path.insert(0, str(REPO / "src"))

from tern import config                                   # noqa: E402

RUN = config.RUN
OUT = config.OUT                                          # results/<run>
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = config.OUT.parent                               # results/
DAYS = config.ROOT                                        # data/days
WORKERS = int(os.environ.get("TERN_WORKERS", config.WORKERS))
