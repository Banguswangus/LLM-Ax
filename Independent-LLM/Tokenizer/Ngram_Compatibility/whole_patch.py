"""Retrieve a complete continuation using only context before its first byte."""
import numpy as np
import torch

class WholePatch:
    def __init__(self, index, raw, samples):
        # For every suffix node, keep the modal 8-byte continuation and support.
        # Train on all offsets with eight available bytes inside one reset window.
        y, offsets = samples
        paths = index.paths(y,offsets)
        words = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw,np.uint8),8)
        packed = np.ascontiguousarray(words).view(np.uint64).ravel()
        table = np.zeros((len(index.keys),3),np.int32)
        for d,path in enumerate(paths):
            starts = np.flatnonzero((offsets>=d)&(offsets<=56))
            nodes = path[starts]
            values = packed[starts]
            order = np.lexsort((values,nodes))
            nodes,values = nodes[order],values[order]
            runs = np.flatnonzero(np.r_[True,(nodes[1:]!=nodes[:-1])|(values[1:]!=values[:-1])])
            freq = np.diff(np.r_[runs,len(nodes)])
            groups = nodes[runs]
            # Highest count wins. Use packed byte order to break ties.
            ranking = np.lexsort((values[runs],-freq,groups))
            best = ranking[np.r_[True,np.diff(groups[ranking])!=0]]
            keys = groups[best]
            table[keys,0] = starts[order[runs[best]]]
            table[keys,1] = freq[best]
            table[keys,2] = np.diff(np.r_[np.flatnonzero(np.r_[True,np.diff(nodes)!=0]),len(nodes)])
        self.table = torch.tensor(table,device="cuda")
        self.text = torch.tensor(np.frombuffer(raw,np.uint8).copy(),device="cuda")
        self.columns = torch.arange(8,device="cuda")

    def propose(self, nodes, min_hits, min_share):
        start,hits,total = self.table[nodes[::8]].unbind(1)
        accept = (hits>=min_hits)&(hits>=min_share*total)
        words = self.text[start[:,None]+self.columns]
        return words,accept

def subset(batch, use_neural):
    # One decision per patch. No neural state or local logits for bypassed rows.
    hist, _, pos, prev, context, _ = batch
    ids = torch.where(use_neural)[0]
    remap = torch.arange(len(ids),device=ids.device).repeat_interleave(8)
    return (hist[ids],remap,pos.view(-1,8)[ids].flatten(),prev.view(-1,8)[ids].flatten(),
            context.view(-1,8,8)[ids].reshape(-1,8))
