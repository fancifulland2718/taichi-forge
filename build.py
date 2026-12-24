#!/usr/bin/env python3

import sys
from pathlib import Path

path = Path(__file__).resolve().parent / ".github" / "workflows" / "scripts"
sys.path.insert(0, str(path))

if __name__ == "__main__":
    import ti_build.entry

    sys.exit(ti_build.entry.main())
