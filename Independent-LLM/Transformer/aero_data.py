"""Stage NASA Glenn explanatory prose for a separate aviation transfer check."""
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from .aviation import CACHE,sha,download,clean
import json
import subprocess
from pathlib import Path

BASE = "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/"
INDEX = BASE+"learn-about-aerodynamics/"
REPORT = Path(__file__).parent/"aero_manifest.json"

def get_page(url):
    slug = url.rstrip("/").split("/")[-1]
    try:
        raw = download(("aero-"+slug+".html",url))
    except subprocess.CalledProcessError as e:
        return dict(url=url,error=f"curl exit {e.returncode}")
    soup = BeautifulSoup(raw.decode("utf8",errors="replace"),"html.parser")
    title = soup.title.get_text(strip=True).split("|")[0].strip().replace("\ufffd","'")
    if re.search("calculator|simulator|trajectory",title,re.I):
        return dict(url=url,excluded="interactive or calculator page")
    lines = []
    for tag in soup.select("main p"):
        if tag.find_parent(["footer","nav","aside","figure","table"]):
            continue
        text = clean(tag.get_text(" ",strip=True))
        if len(text)>=65 and "\ufffd" not in text and "JavaScript" not in text:
            lines.append(text)
    return dict(url=url,title=title,source_hash=sha(raw),lines=lines)

def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    raw = download(("aero-index.html",INDEX))
    soup = BeautifulSoup(raw,"html.parser")
    links = [urljoin(INDEX,a["href"]) for a in soup.select("main a[href]")]
    urls = list(dict.fromkeys(url for url in links if re.fullmatch(re.escape(BASE)+r"[a-z0-9-]+/",url)
                             and not re.search("ballistic|simulator|interactive|trajectory",url)))
    seen = set()
    report = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for page in pool.map(get_page,urls):
            lines = []
            for line in page.pop("lines",[]):
                if line.casefold() not in seen:
                    lines.append(line)
                    seen.add(line.casefold())
            text = "\n".join(lines).encode()
            if len(text)>=500:
                filename = "nasa-"+page["url"].rstrip("/").split("/")[-1]+".txt"
                (CACHE/filename).write_bytes(text)
                page.update(file=filename,bytes=len(text),sha256=sha(text))
            report.append(page)
    print(len(report),sum("file" in p for p in report),sum(p.get("bytes",0) for p in report))
    REPORT.write_text(json.dumps(report,indent=2),encoding="utf8",newline="\n")

if __name__=="__main__":
    main()
