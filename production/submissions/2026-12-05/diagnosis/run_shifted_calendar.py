"""Diagnostic: run a production release with the networks' calendar inputs shifted by SHIFT days (inputs unchanged otherwise).

    SHIFT=-28 python production/submissions/2026-12-05/diagnosis/run_shifted_calendar.py run --release ... (same arguments as production run)
Patches chromantis.dataset.episodes.calendar before the model code imports it; the annual sine/cosine and the
Christmas-timing feature then describe a date SHIFT days away. Used with correction_strength 0 so the trees play no part."""
import os, sys
from datetime import date, timedelta
import chromantis.dataset.episodes as ep
shift, original = int(os.environ['SHIFT']), ep.calendar
ep.calendar = lambda days, dynamics=True: original([(date.fromisoformat(d) + timedelta(days=shift)).isoformat() for d in days], dynamics)
from chromantis.production.__main__ import main
sys.exit(main())
