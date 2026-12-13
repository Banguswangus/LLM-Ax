"""Local read-only experiment viewer. Run from Independent-LLM as a module."""
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np
from ..BPE_Baseline.codec import Codec
from ..Error_Correction.hamming import Hamming, integer
from ..Entropy_Patching.patch import patch
from ..Experiments.data import OUT,ROOT
from ..Experiments.boundary_data import OUT as BOUNDARY_OUT

def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))

@lru_cache(maxsize=4)
def codec(size):
    return Codec(read('merges.json')[:size-256])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url=urlparse(self.path)
        q=parse_qs(url.query,keep_blank_values=True)
        try:
            if url.path=='/':
                return self.reply(Path(__file__).with_name('index.html').read_bytes(),'text/html')
            if url.path=='/results':
                return self.obj({p.stem:read(p.name) for p in sorted(OUT.glob('*.json')) if p.stem not in {'merges','corpus','entropy','codebook'}})
            if url.path=='/math':
                return self.reply((ROOT/'Mathematical_Specification.md').read_bytes(),'text/plain')
            if url.path=='/boundaries':
                files = sorted(BOUNDARY_OUT.glob('*-[0-9]*.json'))
                return self.obj({p.stem:json.loads(p.read_text()) for p in files})
            if url.path=='/inspect':
                raw=q.get('text',[''])[0].encode()[:1024]
                size=int(q.get('size',['4096'])[0])
                if size not in (4096,8192,16384,32768):
                    raise ValueError('Unsupported vocabulary size')
                c=codec(size)
                ids=c.encode(raw)
                return self.obj(dict(bytes=len(raw),exact=c.decode(ids)==raw,tokens=[[i,c.vocab[i].hex(' ')] for i in ids],
                    patches=[s.hex(' ') for s in patch(raw,np.array(read('entropy.json')))]))
            if url.path=='/ecc':
                i=int(q.get('id',['0'])[0])
                mask=int(q.get('mask',['0'])[0])
                if not 0<=i<32768 or not 0<=mask<2**20:
                    raise ValueError('Value outside code range')
                h=Hamming()
                c=h.encode([i])
                r=c^((mask>>np.arange(20))&1).astype(np.uint8)
                return self.obj(dict(bits=r[0].tolist(),syndrome=int(integer((r@h.H.T)%2)[0]),decoded=int(h.hard(r)[0])))
            self.send_error(404)
        except (ValueError,UnicodeError) as exc:
            self.send_error(400,str(exc))
    def obj(self,obj):
        self.reply(json.dumps(obj).encode(),'application/json')
    def reply(self,data,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
