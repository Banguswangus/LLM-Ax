"""Offline, pinned LLM Ax Aero corpus builder."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from Transformer import aviation as av
from Tokenizer.BPE_Baseline.codec import Codec, train

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "Transformer"
DEFAULT = HERE / "builds/aero-v2"
SPLITS = ("train", "validation", "test")
FILES = {"corpus.json","merges.json","tokens.npz","report.html","rejected.jsonl",
         *(s+".jsonl" for s in SPLITS)}

def read(path):
    return json.loads(path.read_bytes())

def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2)+"\n").encode())

def require(ok, label):
    if not ok:
        raise ValueError(label)

def pinned():
    return read(BASE/"runs/aviation-v1/corpus.json"), read(BASE/"aero_manifest.json")

def transfer(records):
    kept = {}
    for item in records:
        if "file" not in item:
            continue
        name = item["file"]
        require(Path(name).name == name and name not in kept, name)
        raw = (av.CACHE/name).read_bytes()
        require(len(raw)==item["bytes"] and av.sha(raw)==item["sha256"], name)
        kept[name] = item
    require(bool(kept), "empty transfer set")
    return kept

def reject(line):
    if "\ufffd" in line or any(ord(c)<32 or 127<=ord(c)<=159 for c in line):
        return "damaged_text"
    if re.search(r"<(?:script|style|html|body)\b",line,re.I):
        return "markup"
    words = line.casefold().split()
    if len(words)>=20 and len(set(words))<=3:
        return "repetition"
    return None

def linefile(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")

def check_baseline(groups, old):
    for split, docs in groups.items():
        expected = old["documents"][split]
        require(docs.keys()==expected.keys(), split)
        for name, raw in docs.items():
            require(av.sha(raw)==expected[name]["sha256"], name)

def build(out):
    old, nasa = pinned()
    held = transfer(nasa)
    origins = defaultdict(set)
    docs, sources = av.acquire(pinned=old["sources"], origins=origins)
    counts = Counter(input_lines=sum(map(len,docs.values())))
    groups, dropped = av.prepare(docs, counts)
    check_baseline(groups, old)
    rejected = []
    for name, raw in groups["train"].items():
        kept = []
        for i, line in enumerate(raw.decode().split("\n")[:-1],1):
            why = reject(line)
            if why:
                counts[why] += 1
                rejected.append(dict(name=name,line=i,reason=why,sha256=av.sha(line.encode())))
            else:
                kept.append(line)
        clean = ("\n".join(kept)+"\n").encode()
        require(len(clean)>=512, name)
        groups["train"][name] = clean
    linefile(out/"rejected.jsonl",rejected)
    merges = train(groups["train"].values(),4096)
    codec = Codec(merges)
    require(len(codec.vocab)==4096,"vocabulary")
    save(out/"merges.json",merges)
    arrays, meta, totals = {}, {}, {}
    for split, group in groups.items():
        linefile(out/(split+".jsonl"), (dict(name=n,text=b.decode()) for n,b in group.items()))
        meta[split] = {}
        mix = Counter()
        for name, raw in group.items():
            source = "CFR" if name.startswith("part-") else "AIM"
            mix[source] += len(raw)
            ids = np.asarray(codec.encode(raw),dtype="<u2")
            arrays[name] = ids
            meta[split][name] = dict(bytes=len(raw),tokens=len(ids),sha256=av.sha(raw),
                                     source=source,files=sorted(origins[name]))
        totals[split] = dict(documents=len(group),bytes=sum(mix.values()),by_source=dict(mix),
                             tokens=sum(len(arrays[n]) for n in group))
    np.savez_compressed(out/"tokens.npz",**arrays)
    summary = dict(version="aero-v2",totals=totals,filters=dict(counts),
                   transfer_documents=len(held),transfer_bytes=sum(r["bytes"] for r in held.values()),
                   excluded_manifest_entries=len(nasa)-len(held),sources_verified=len(sources))
    save(out/"corpus.json",dict(summary=summary,sources=sources,documents=meta,
                                duplicates=dropped,transfer=held))
    rows = "".join(f"<tr><td>{s}</td><td>{v['documents']}</td><td>{v['bytes']:,}</td>"
                   f"<td>{v['tokens']:,}</td><td>{v['by_source']['CFR']/v['bytes']:.1%}</td></tr>"
                   for s,v in totals.items())
    (out/"report.html").write_text(f"""<!doctype html><meta charset=utf-8><title>LLM Ax Aero</title>
<style>body{{margin:6% auto;max-width:850px;font:18px system-ui;color:#15384a}}
table{{width:100%;text-align:right}}td,th{{padding:12px;border-bottom:1px solid #ccc}}
td:first-child{{text-align:left}}pre{{background:#eff6f6;padding:20px}}</style>
<h1>LLM Ax Aero / v2</h1><p>Offline corpus · 4,096 byte BPE vocabulary · CFR share by bytes</p>
<table><tr><th>Split<th>Documents<th>Bytes<th>Tokens<th>CFR</tr>{rows}</table>
<p>{len(held)} NASA documents reserved separately for transfer testing.</p>
<h2>Quality audit</h2><pre>{json.dumps(dict(counts),indent=2)}</pre>
<a href="corpus.json">Document provenance and checksums</a>""",encoding="utf8",newline="\n")
    save(out/"checksums.json",{n:av.sha((out/n).read_bytes()) for n in sorted(FILES)})

def verify(out):
    checks = read(out/"checksums.json")
    require(set(checks)==FILES,"file inventory")
    for name, digest in checks.items():
        require(av.sha((out/name).read_bytes())==digest,name)
    old, nasa = pinned()
    data = read(out/"corpus.json")
    require(data["sources"]==old["sources"] and data["transfer"]==transfer(nasa),"provenance")
    for name, item in old["sources"].items():
        require(av.sha((av.CACHE/name).read_bytes())==item["sha256"],name)
    codec = Codec(read(out/"merges.json"))
    seen, names = set(), set()
    with np.load(out/"tokens.npz",allow_pickle=False) as arrays:
        for split in SPLITS:
            meta = data["documents"][split]
            require(meta.keys()==old["documents"][split].keys(),split)
            found = set()
            for row in (out/(split+".jsonl")).read_text("utf8").split("\n"):
                if not row:
                    continue
                record = json.loads(row)
                name, text = record["name"],record["text"]
                raw, seq = text.encode(), arrays[name]
                item = meta[name]
                require(name not in names and item["files"] and set(item["files"])<=data["sources"].keys(),name)
                names.add(name)
                found.add(name)
                require(seq.dtype=="<u2" and len(seq)==item["tokens"] and codec.decode(seq)==raw,name)
                require(len(raw)==item["bytes"] and av.sha(raw)==item["sha256"],name)
                if split!="train":
                    require(item["sha256"]==old["documents"][split][name]["sha256"],name)
                for line in text.splitlines():
                    key = av.clean(line).casefold()
                    require(key not in seen,"duplicate paragraph "+name)
                    seen.add(key)
            require(found==meta.keys(),split)
        require(names==set(arrays.files),"token inventory")
    return data["summary"]

def run(out):
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"candidate"
        stage.mkdir()
        build(stage)
        summary = verify(stage)
        if out.exists():
            verify(out)
            require(read(stage/"checksums.json")==read(out/"checksums.json"),"build differs, choose new --out")
        else:
            stage.rename(out)
        return summary

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    print(json.dumps((verify if args.verify else run)(args.out),indent=2))
