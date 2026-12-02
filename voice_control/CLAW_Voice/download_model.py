"""Download official Vosk model once; runtime uses local files only."""
from pathlib import Path
import tempfile
import urllib.request
import zipfile

root = Path(__file__).resolve().parent / 'models'
name = 'vosk-model-small-en-us-0.15'
root.mkdir(exist_ok=True)
if (root / name).exists():
    raise SystemExit('Model directory already exists; no changes made.')
with tempfile.TemporaryDirectory() as temp:
    archive = Path(temp) / 'model.zip'
    print('Downloading official Vosk English model (~40 MB)...')
    urllib.request.urlretrieve(f'https://alphacephei.com/vosk/models/{name}.zip', archive)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            destination = (root / entry.filename).resolve()
            if not destination.is_relative_to(root.resolve()):
                raise ValueError('Unsafe archive path')
        z.extractall(root)
print('Ready:', root / name)
