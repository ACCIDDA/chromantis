"""Score the calendar-off CV experiments with metrocast_cv_score (same scoring as the October search).
Usage: TRACK=short|long python score_cal0.py   (writes ROOT/cv-ranking.csv; reference = calendar-on recipe)"""
import json, os, sys
from pathlib import Path
sys.argv = [sys.argv[0], '--device', 'cuda', '--max-runs', '100']
import metrocast_cv_score as s
short = os.environ.get('TRACK', 'short') == 'short'
s.ROOT = Path('experiments/metrocast-cal0-20261202') / ('cv' if short else 'cvlong')
s.ROOT.mkdir(parents=True, exist_ok=True)
study = json.loads((s.ROOT.parent / ('cv.json' if short else 'cvlong.json')).read_text())
ref = next(v for k, v in study['candidates'].items() if not k.endswith('_cal0'))
(s.ROOT / 'tree.json').write_text(json.dumps(dict(rounds=['metrocast-cal0-cv' if short else 'metrocast-cal0-cvlong'], reference=ref)))
s.main()
