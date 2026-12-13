"""Extract sentence text from pinned Universal Dependencies splits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess

SOURCES = {"English-EWT": "en_ewt", "Spanish-AnCora": "es_ancora",
           "Chinese-GSD": "zh_gsd", "Arabic-PADT": "ar_padt"}
CACHE = Path(os.environ["LOCALAPPDATA"]) / "independent-llm-ud-2.15"
OUT = Path(os.environ.get("BOUNDARY_OUT", Path(__file__).resolve().parents[1] / "Benchmarks/v2"))

def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8", newline="\n")
    temp.replace(path)

def fetch(item):
    treebank, split = item
    filename = f"{SOURCES[treebank]}-ud-{split}.conllu"
    url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_{treebank}/r2.15/{filename}"
    path = CACHE / filename
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "90",
                        "-o", str(tmp), url], check=True)
        tmp.replace(path)
    raw = path.read_bytes()
    lines = [line[9:] for line in raw.splitlines() if line.startswith(b"# text = ")]
    if not lines:
        raise ValueError(filename)
    print(filename, len(lines), flush=True)
    return lines, dict(url=url, sha256=hashlib.sha256(raw).hexdigest())

def corpus():
    CACHE.mkdir(exist_ok=True)
    keys = [(name, split) for name in SOURCES for split in ("train", "test")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = dict(zip(keys, pool.map(fetch, keys)))
    data = {}
    manifest = {}
    for name in SOURCES:
        train, test = [records[name, split][0] for split in ("train", "test")]
        seen = set(train)
        clean = [line for line in test if line not in seen]
        pair = (b"\n".join(train)[:131072], b"\n".join(clean)[:16384])
        assert tuple(map(len, pair)) == (131072, 16384), name
        data[name] = pair
        manifest[name] = {split: records[name, split][1] for split in ("train", "test")}
        manifest[name]["removed_test_sentences"] = len(test)-len(clean)
        manifest[name]["slice_sha256"] = [hashlib.sha256(x).hexdigest() for x in pair]
    return data, manifest

if __name__ == "__main__":
    save("sources", corpus()[1])
