"""Stage temporary Firefox add-on in a private directory for local pairing."""
from pathlib import Path
import secrets
import shutil
import sys

key_path, target = map(Path, sys.argv[1:3])
port = int(sys.argv[3]) if len(sys.argv) == 4 else 8765
key = secrets.token_hex(32)
target.mkdir(mode=0o700)
with key_path.open('x') as f:
    key_path.chmod(0o600)
    f.write(key)
for name in ('manifest.json', 'turn.js', 'background.js'):
    shutil.copyfile(Path(__file__).with_name(name), target / name)
(target / 'pair.js').write_text(f'const pairKey = "{key}", pairPort = {port};\n')
