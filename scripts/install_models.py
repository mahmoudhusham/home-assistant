"""Installs trained weights + reports into the project.

The weights are git-ignored. After running a Colab notebook you get `<name>_export.zip`; either unzip it in the
project root yourself or run:
    python scripts/install_models.py path/to/care_labels_export.zip [path/to/fridge_export.zip]
It also accepts direct URLs (e.g. a release asset or a shared-drive direct link):
    python scripts/install_models.py https://example.com/care_labels_export.zip
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(src: str):
    data = urllib.request.urlopen(src).read() if src.startswith("http") else Path(src).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if n.endswith("/") or not n.split("/")[0] in ("models", "reports", "mlruns"):
                continue
            dest = (ROOT / n).resolve()
            if ROOT not in dest.parents:
                raise ValueError(f"unsafe path in zip: {n}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(n))
            print("installed", n)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for a in sys.argv[1:]:
        install(a)
    print("done — restart the API so it picks up the new weights")
