"""Pinned by source-file hashes. CPython 3.12.9 standard library plus authored samples."""
import hashlib, json, os, random, sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("TOKENIZER_RUN_DIR", ROOT / "Tokenizer/Benchmarks/v1")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=True,indent=1),encoding="utf8")

def corpus():
    lib = Path(sysconfig.get_path("stdlib"))
    files = sorted(lib.glob("*.py"),key=lambda p:p.name)
    train, valid, manifest = [], {}, {}
    for i,p in enumerate(files):
        data = p.read_bytes().replace(b'\r\n',b'\n')
        manifest[p.name] = hashlib.sha256(data).hexdigest()
        if i % 9 == 1:
            valid.setdefault("code",[]).append(data[:1600])
        else:
            train.append(data)
    templates = {
        "prose":["The {a} bird crossed the {b} field before sunrise.", "At station {a}, the reader found {b} pages."],
        "multilingual":["第{a}号车到达第{b}站。", "من {a} إلى {b}.", "Entre {a} y {b} árboles.", "खण्ड {a} से {b} तक।"],
        "math":["f({a}) = {a}² + {b}", "∑ xᵢ = {a} mod {b}"]}
    for j in range(2):
        rng = random.Random(7331+j)
        for domain, patterns in templates.items():
            lines = [rng.choice(patterns).format(a=rng.randrange(1000)+1000*j,b=rng.randrange(1,1000)).encode() + b'\n' for _ in range(1600 if not j else 96)]
            if j:
                valid[domain] = lines
            else:
                train.extend(lines)
    valid['random'] = [random.Random(808).randbytes(8192)]
    return train, {k:b''.join(v) for k,v in valid.items()}, manifest
