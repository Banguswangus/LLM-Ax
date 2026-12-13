"""LLM Ax dense causal transformer. Shapes are batch, time, hidden width."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    vocab: int = 4096
    context: int = 512
    width: int = 320
    layers: int = 8
    heads: int = 8
    kv_heads: int = 4
    ff: int = 832

def rotate(x, cos, sin):
    even, odd = x[...,::2], x[...,1::2]
    return torch.stack((even*cos-odd*sin, odd*cos+even*sin),-1).flatten(-2)

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.width//cfg.heads
        self.q_width = cfg.width
        self.kv_width = self.head_dim*cfg.kv_heads
        self.norm = nn.RMSNorm(cfg.width,eps=1e-5)
        self.qkv = nn.Linear(cfg.width,cfg.width+2*self.kv_width,bias=False)
        self.out = nn.Linear(cfg.width,cfg.width,bias=False)
        self.ff_norm = nn.RMSNorm(cfg.width,eps=1e-5)
        self.up = nn.Linear(cfg.width,2*cfg.ff,bias=False)
        self.down = nn.Linear(cfg.ff,cfg.width,bias=False)

    def forward(self,x,cos,sin):
        batch,length,_ = x.shape
        parts = self.qkv(self.norm(x)).split((self.q_width,self.kv_width,self.kv_width),dim=-1)
        q,k,v = [p.reshape(batch,length,-1,self.head_dim).transpose(1,2) for p in parts]
        cos,sin = cos.to(q.dtype),sin.to(q.dtype)
        attention = F.scaled_dot_product_attention(
            rotate(q,cos,sin),rotate(k,cos,sin),v,is_causal=True,enable_gqa=True)
        x = x+self.out(attention.transpose(1,2).reshape(batch,length,-1))
        gate,value = self.up(self.ff_norm(x)).chunk(2,-1)
        return x+self.down(F.silu(gate)*value)

class Ax(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab+1,cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.width,eps=1e-5)
        dim = cfg.width//cfg.heads
        angles = torch.outer(torch.arange(cfg.context).float(),10000**(-torch.arange(0,dim,2)/dim))
        self.register_buffer("cos",angles.cos(),persistent=False)
        self.register_buffer("sin",angles.sin(),persistent=False)
        for p in self.parameters():
            if p.ndim>1:
                nn.init.normal_(p,std=.02)
        for block in self.blocks:
            for proj in (block.out,block.down):
                nn.init.normal_(proj.weight,std=.02/(2*cfg.layers)**.5)

    def forward(self,ids):
        length = ids.size(1)
        if length>self.cfg.context:
            raise ValueError("Context length exceeded")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x,self.cos[:length],self.sin[:length])
        return F.linear(self.norm(x),self.embedding.weight[:self.cfg.vocab])
