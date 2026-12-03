"""Download the 2026-12-05 files of the FluSight Hub's open pull requests to production/output/2026-12-02/pending/<model>/."""
import json, subprocess, urllib.request
from pathlib import Path
O = Path('production/output/2026-12-02/pending')
pulls = json.loads(subprocess.check_output(['gh', 'pr', 'list', '--repo', 'cdcepi/FluSight-forecast-hub', '--state', 'open', '--limit', '200',
                                            '--json', 'number,files,headRefOid,headRepository,headRepositoryOwner']))
for pr in pulls:
    for f in pr['files']:
        p = Path(f['path'])
        if p.parts[0] == 'model-output' and p.suffix in ('.csv', '.parquet') and p.name.startswith('2026-12-05-') and p.parent.name != 'ACCIDDA-Chromantis':
            url = f"https://raw.githubusercontent.com/{pr['headRepositoryOwner']['login']}/{pr['headRepository']['name']}/{pr['headRefOid']}/{f['path']}"
            (O / p.parent.name).mkdir(parents=True, exist_ok=True)
            (O / p.parent.name / p.name).write_bytes(urllib.request.urlopen(url).read())
            print(pr['number'], p.parent.name)
