import hashlib
import json
import os
import tempfile
from pathlib import Path


def restore(root):
    assets = root / "site/wuu-tts/assets"
    graphs = json.loads((assets / "graphs.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for key, spec in manifest.items():
        target = root / spec["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
        try:
            with tmp:
                for part in graphs[key]["parts"]:
                    data = (assets / "weights" / part["name"]).read_bytes()
                    if hashlib.sha256(data).hexdigest() != part["sha256"]:
                        raise ValueError(part["name"])
                    digest.update(data)
                    tmp.write(data)
                if tmp.tell() != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
                    raise ValueError(key)
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    restore(Path(__file__).resolve().parent)
