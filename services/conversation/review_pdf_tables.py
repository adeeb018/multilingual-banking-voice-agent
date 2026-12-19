"""Run the manual PDF-table review CLI from the repository root."""

import sys
from pathlib import Path

SECTION_B_ROOT = Path(__file__).resolve().parent
if str(SECTION_B_ROOT) not in sys.path:
    sys.path.insert(0, str(SECTION_B_ROOT))

from app.kb.review_cli import main

raise SystemExit(main())
