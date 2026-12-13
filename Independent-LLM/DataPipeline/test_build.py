import unittest
from collections import Counter
from unittest.mock import patch
from DataPipeline import build as b

class Quality(unittest.TestCase):
    def test_rules(self):
        self.assertIsNone(b.reject("α = 5°, Mach 0.8, T = 288 K"))
        self.assertEqual(b.reject("a\ufffdb"),"damaged_text")
        self.assertEqual(b.reject("<script>alert"),"markup")
        self.assertEqual(b.reject("loop "*21),"repetition")

    def test_pinned_fail_closed(self):
        with patch.object(b.av,"download",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"checksum"):
                b.av.acquire(pinned={"cfr1.xml":{"url":"offline","sha256":"wrong"}})

    def test_reproduce(self):
        with b.TemporaryDirectory() as temp, patch.object(b.av,"download",side_effect=AssertionError):
            path = b.Path(temp)/"output"
            self.assertEqual(b.run(path),b.verify(b.DEFAULT))
            self.assertEqual(b.read(path/"checksums.json"),b.read(b.DEFAULT/"checksums.json"))
            (path/"train.jsonl").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"train.jsonl"):
                b.verify(path)

    def test_duplicates(self):
        line = "Repeated sentence from both sources."
        docs = {name:[name*130,line,"123","1"*20] for name in [*b.av.SPLIT,"training"]}
        docs["training"][1] = line.upper()
        counts = Counter()
        groups,n = b.av.prepare(docs, counts)
        self.assertEqual(n,len(b.av.SPLIT))
        self.assertEqual(counts["short_or_nonalpha"],2*len(docs))
        self.assertNotIn(line.encode(),groups["test"]["part-33"])
