"""Exact log partition and MAP over shortened Hamming codewords in syndrome space."""
import torch

class SyndromeTrellis:
    def __init__(self,code,device):
        size=2**code.H.shape[0]
        states=torch.arange(size,device=device)
        self.perm=[states^i for i in range(1,code.n+1)]
        self.increments=[0]*code.n
        for digit,column in enumerate(code.data):
            self.increments[column]=1<<digit

    def start(self,logits):
        # A finite sentinel keeps gradients defined at temporarily unreachable states.
        # Scores in the measured float32 experiment are far smaller than 1e30.
        row=logits.new_full((len(logits),len(self.perm[0])),-1e30)
        row[:,0]=0.
        return row

    def log_partition(self,logits):
        row=self.start(logits)
        for i,perm in enumerate(self.perm):
            row=torch.logaddexp(row,row.index_select(1,perm)+logits[:,i:i+1])
        return row[:,0]

    def best(self,logits):
        row=self.start(logits)
        ids=torch.zeros_like(row,dtype=torch.long)
        for i,perm in enumerate(self.perm):
            flip=row.index_select(1,perm)+logits[:,i:i+1]
            other=ids.index_select(1,perm)+self.increments[i]
            # Match the enumeration's lowest-ID tie break.
            take=(flip>row)|((flip==row)&(other<ids))
            row=torch.maximum(row,flip)
            ids=torch.where(take,other,ids)
        return ids[:,0]
