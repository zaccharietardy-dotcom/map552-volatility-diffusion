"""The scripts are not installed as a package: every test process must find them, in any order."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
