"""Civil aviation pilot corpus. Run from Independent-LLM as a module."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
import numpy as np
from Tokenizer.BPE_Baseline.codec import Codec, train

CACHE = Path(os.environ["LOCALAPPDATA"]) / "LLM-Ax-Civil-Aviation"
OUT = Path(os.environ.get("AX_TRANSFORMER_OUT",Path(__file__).parent/"runs/aviation-v1"))
AIM = "https://www.faa.gov/air_traffic/publications/atpubs/aim_html/"
CFR = "https://www.govinfo.gov/bulkdata/CFR/2025/title-14/CFR-2025-title14-vol"
PARTS = {1,21,23,25,26,27,29,33,34,36,39,43,45,47,60,61,63,65,67,91,97,
         107,119,121,125,129,135,137,139,141,142,145,147,150,151,152,157,158,161,171}
SPLIT = {"part-23":"validation","part-65":"validation","part-139":"validation",
         "part-33":"test","part-141":"test","part-145":"test",
         "chap2_section_1":"validation","chap7_section_3":"validation",
         "chap8_section_1":"test","chap7_section_2":"test"}
def save(name,value):
    OUT.mkdir(exist_ok=True,parents=True)
    file = OUT/name
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=1),encoding="utf8",newline="\n")
    tmp.replace(file)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def download(item):
    filename,url = item
    file = CACHE/filename
    if not file.exists():
        tmp = file.with_suffix(".part")
        subprocess.run(["curl.exe","-fsSL","--retry","2","--max-time","60",url,"-o",str(tmp)],check=True)
        tmp.replace(file)
    return file.read_bytes()

def clean(text):
    return " ".join(unicodedata.normalize("NFC",text).replace("\xad","").split())

def acquire(*, pinned=None, origins=None):
    if pinned is not None:
        def local(item):
            name, _ = item
            if Path(name).name != name:
                raise ValueError(name)
            raw = (CACHE/name).read_bytes()
            if sha(raw) != pinned[name]["sha256"]:
                raise ValueError("Source checksum mismatch: "+name)
            return raw
        return parse_sources({k:v["url"] for k,v in pinned.items()}, local, origins)
    CACHE.mkdir(parents=True,exist_ok=True)
    index = download(("aim.html",AIM)).decode("utf8")
    pages = sorted(set(re.findall(r"chap[1-8]_section_\d+\.html",index)))
    assert len(pages)>=30
    urls = {f"cfr{i}.xml":f"{CFR}{i}.xml" for i in (1,2,3)}
    urls.update({page:AIM+page for page in pages})
    return parse_sources(urls, download, origins)

def parse_sources(urls, reader, origins):
    docs = defaultdict(list)
    sources = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for name,raw in zip(urls,workers.map(reader,urls.items())):
            sources[name] = dict(url=urls[name],sha256=sha(raw))
            if name.endswith(".xml"):
                for sec in ET.fromstring(raw).iter("SECTION"):
                    number = clean(sec.findtext("SECTNO",""))
                    match = re.search(r"(\d+)\.",number)
                    if not match or int(match[1]) not in PARTS:
                        continue
                    lines = [clean("".join(p.itertext())) for p in sec.findall("P")]
                    if lines:
                        if origins is not None:
                            origins["part-"+match[1]].add(name)
                        docs["part-"+match[1]].extend([clean(number+" "+sec.findtext("SUBJECT","")),*lines])
            else:
                if origins is not None:
                    origins[name[:-5]].add(name)
                soup = BeautifulSoup(raw,"html.parser")
                body = soup.select_one("main .conbody")
                if body is None:
                    raise ValueError(name)
                for tag in body.select("table,figure,script,style"):
                    tag.decompose()
                for p in body.select("h4,p,li"):
                    if p.name=="li" and p.find(["p","li"]):
                        continue
                    docs[name[:-5]].append(clean(p.get_text(" ",strip=True)))
    return docs,sources

def prepare(docs, counts):
    splits = {s:{} for s in ("train","validation","test")}
    seen = set()
    dropped = 0
    for split,group in splits.items():
        for name,lines in sorted(docs.items()):
            if SPLIT.get(name,"train")!=split:
                continue
            keep = []
            for line in lines:
                if len(line)<12 or not any(c.isalpha() for c in line):
                    counts["short_or_nonalpha"] += 1
                    continue
                key = line.casefold()
                if key in seen:
                    counts["duplicate"] += 1
                    dropped += 1
                    continue
                seen.add(key)
                keep.append(line)
            raw = ("\n".join(keep)+"\n").encode()
            if len(raw)>=512:
                group[name] = raw
            else:
                counts["small_documents"] += 1
    assert all(name in splits[s] for name,s in SPLIT.items())
    return splits,dropped

def main():
    if (OUT/"best.pt").exists():
        raise FileExistsError("Set AX_TRANSFORMER_OUT to a new directory to preserve the trained run")
    docs,sources = acquire()
    splits,dropped = prepare(docs, defaultdict(int))
    print({s:(len(g),sum(map(len,g.values()))) for s,g in splits.items()},flush=True)
    merges = train(splits["train"].values(),4096)
    codec = Codec(merges)
    assert len(codec.vocab)==4096
    summary = {}
    arrays = {}
    for split,group in splits.items():
        summary[split] = {}
        for name,raw in group.items():
            ids = codec.encode(raw)
            assert codec.decode(ids)==raw
            arrays[name] = np.array(ids,np.uint16)
            summary[split][name] = dict(bytes=len(raw),tokens=len(ids),sha256=sha(raw))
    save("merges.json",merges)
    save("corpus.json",dict(sources=sources,documents=summary,duplicates=dropped))
    np.savez_compressed(OUT/"tokens.npz",**arrays)
    print("Verified",len(arrays),"round trips",flush=True)

if __name__=="__main__":
    main()
