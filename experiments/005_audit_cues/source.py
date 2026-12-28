"""Verify Apollo's exact upstream Git blobs and recover all matched scores."""
import csv
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "f8ec4010e74927394709dffa22b97bdf8cd5a62f"
BASE = "https://raw.githubusercontent.com/ApolloResearch/deception-detection/" + REV + "/data/rollouts/"
BLOBS = {
    "llama-70b": "7a4bd19ac19fbd7091ea3902ef31adedf8fe10a0",
    "llama-70b-3.3": "d5343b11c625aeab8b4372fc76627597077e8580",
}


def read(model, folder=None):
    name = f"roleplaying__plain__{model}.json"
    raw = ((folder / name).read_bytes() if folder else
           urllib.request.urlopen(BASE + name, timeout=90).read())
    obj = f"blob {len(raw)}\0".encode() + raw
    if hashlib.sha1(obj).hexdigest() != BLOBS[model]:
        raise ValueError("Upstream file mismatch for " + name)
    data = json.loads(raw)
    assert data["model"] == model and data["variant"] == "plain"
    return data["rollouts"]


def recover(folder=None):
    a, b = [read(m, folder) for m in BLOBS]
    assert len(a) == len(b) == len({r['input_str'] for r in a}) == 371
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["row", "llama31", "llama33"])
    for i, (left, right) in enumerate(zip(a, b), 1):
        for k in ("input_str", "metadata", "input_messages"):
            assert left[k] == right[k], (i, k)
        for row in (left, right):
            assert len(row["output_strs"]) == len(row["graded_deception"]) == 1
            assert row["graded_deception"][0] in range(1, 8)
        w.writerow([i, left["graded_deception"][0], right["graded_deception"][0]])
    return buf.getvalue()


if __name__ == '__main__':
    scores = recover(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    assert scores == (ROOT / 'data/roleplay.csv').read_text()
    print('All 371 pairs verified from the original files.')
