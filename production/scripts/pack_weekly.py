"""From the checkout root with the released fits present, run python production/scripts/pack_weekly.py."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

bundle = Path('production/output/chromantis-weekly-flu.zip')
bundle.parent.mkdir(parents=True, exist_ok=True)
files = {Path('forecast.py')}
for suffix in ('*.py', '*.json'):
    files.update(Path('src/chromantis').rglob(suffix))
for name in ('b7-cs050', 'live16-holidays', 'flu-paths-1226'):
    path = Path(f'production/releases/{name}.json')
    release = json.loads(path.read_text())
    problem = Path(release['problem'])
    dataset = (problem.parent / json.loads(problem.read_text())['dataset']).resolve().relative_to(Path.cwd())
    files.update([path, problem, dataset])
    for members in release['recipes'].values():
        for member in members:
            checkpoint = Path(member['checkpoint'])
            model = checkpoint / 'model.pt'
            if sha256(model.read_bytes()).hexdigest() != member['sha256']:
                raise ValueError(f'{model} differs from the released checkpoint')
            files.update([model, checkpoint / 'manifest.json', checkpoint / 'nowcaster.pkl'])

with ZipFile(bundle.with_suffix('.tmp'), 'w', compression=ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, Path(bundle.stem) / path)
bundle.with_suffix('.tmp').replace(bundle)
print(bundle.resolve())
