"""Diagnostic (2 Dec 2026): run the saved MetroCast fits with the calendar input moved by SHIFT_WEEKS.

The fits are unchanged and read the same ED histories; only the three calendar features the network sees at
inference (annual sine/cosine and weeks to Christmas) are computed for the forecast date + SHIFT_WEEKS weeks.
Negative = the network is told it is earlier in the season. Usage: SHIFT_WEEKS=-4 python this.py <metrocast_submit_export args>
"""
import os, sys
from datetime import date, timedelta
import chromantis.experiment.training as training
from chromantis.dataset.episodes import calendar
k = int(os.environ['SHIFT_WEEKS'])
training.calendar = lambda days, dynamics=True: calendar(
    [(date.fromisoformat(str(d)[:10]) + timedelta(weeks=k)).isoformat() for d in days], dynamics)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrocast_submit_export
metrocast_submit_export.main()
