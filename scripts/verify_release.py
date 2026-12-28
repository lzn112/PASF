"""Check bundled file integrity. This does not certify data rights or numerical validity."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT/'tests/fixtures/release_files.json').read_text(encoding='utf-8'))
    failed = []
    for entry in manifest['files']:
        path = (ROOT/entry['path']).resolve()
        if ROOT not in path.parents or not path.is_file():
            failed.append(entry['path']+': missing or outside repository')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            failed.append(entry['path']+': hash mismatch')
    if failed:
        raise SystemExit('\n'.join(failed))
    print(f"PASS: {len(manifest['files'])} bundled file hashes verified.")

if __name__ == '__main__':
    main()
