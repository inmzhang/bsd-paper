"""Verify the exact set of paper circuit files with their recorded SHA-256 hashes."""
from hashlib import sha256
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    expected = set()
    for entries in manifest.values():
        for entry in entries.values():
            for prefix in ("", "blind_"):
                if prefix + "path" not in entry:
                    continue
                path = root / entry[prefix + "path"]
                if sha256(path.read_bytes()).hexdigest() != entry[prefix + "sha256"]:
                    raise ValueError(f"Checksum mismatch for {path.name}")
                expected.add(path)
    extra = set(root.rglob("*.stim")) - expected
    if extra:
        raise ValueError(f"Unlisted circuits: {sorted(extra)}")
    print(f"Verified {len(expected)} circuit files")


if __name__ == "__main__":
    main()
