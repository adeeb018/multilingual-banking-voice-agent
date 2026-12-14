"""Run ingestion from the repository root with ``python -m services.conversation.app.kb``."""

import sys
from pathlib import Path

SECTION_B_ROOT = Path(__file__).resolve().parents[2]
if str(SECTION_B_ROOT) not in sys.path:
	sys.path.insert(0, str(SECTION_B_ROOT))

from app.kb.ingestion.ingestion_service import main

raise SystemExit(main())