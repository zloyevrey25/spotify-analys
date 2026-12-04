from pathlib import Path
import hashlib
import sys

base = Path(__file__).resolve().parent
module = base / 'tobd2025.py'
expected = 'e3a80d53724f12289e4d434279177a44fccfc1ffc3be18559639d2d71fd58b08'
actual = hashlib.sha256(module.read_bytes()).hexdigest()
print('SHA256:', actual)
if actual != expected:
    raise SystemExit('Файл отличается от проверенного. Распакуйте ZIP с заменой.')
for f in (base / '__pycache__').glob('tobd2025.*.pyc'):
    f.unlink()
sys.path.insert(0, str(base))
import pandas as pd
import tobd2025 as t
print('Модуль:', t.__file__)
raw, _, _ = t.paths(base)
if not raw.is_file():
    raise SystemExit('Исходный Spotify CSV отсутствует. Сначала выполните загрузку в 2.2.')
assert t.blob_hash(raw) == t.BLOB, 'Неверная версия CSV'
d = t.clean(pd.read_csv(raw))
assert isinstance(d, pd.DataFrame), 'clean не вернула таблицу'
assert d.shape == (7800, 29), d.shape
assert d.track_id.nunique() == 931
assert d.artist_key.nunique() == 305
print('OK: ', d.shape, '| треков:', d.track_id.nunique(), '| исполнителей:', d.artist_key.nunique())
print('Интервал MusicBrainz:', t.MB_INTERVAL, 'секунд')
