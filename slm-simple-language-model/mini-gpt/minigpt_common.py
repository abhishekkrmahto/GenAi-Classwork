from pathlib import Path
import json, re, math, torch
from torch import nn
from torch.nn import functional as F

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

CONFIG = {
    "vocab_size": 513, "context_length": 128, "d_model": 128,
    "n_heads": 4, "n_layers": 4, "ffn_hidden": 512, "dropout": 0.1
}

class EducationalByteBPE:
    """Loader for the project's educational byte-level BPE JSON format."""
    def __init__(self, token_bytes, merge_history, eos_id=512):
        self.token_bytes = {int(k): bytes(v) for k,v in token_bytes.items()}
        self.merge_history = []
        for item in merge_history:
            pair = item["pair"] if isinstance(item, dict) else item
            self.merge_history.append((int(pair[0]), int(pair[1])))
        self.eos_id = eos_id
        self.itos_bytes = dict(self.token_bytes)
        for new_id, (left,right) in enumerate(self.merge_history, start=256):
            if left not in self.itos_bytes or right not in self.itos_bytes:
                raise ValueError(f"Merge references missing token: {(left,right)}")
            self.itos_bytes[new_id] = self.itos_bytes[left] + self.itos_bytes[right]
        if len(self.itos_bytes) != 512:
            raise ValueError(f"Expected 512 byte/BPE tokens, found {len(self.itos_bytes)}")
        self.pretokenizer = re.compile(r"\s+|\S+")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"token_bytes", "merge_history"}
        if not required.issubset(data):
            raise ValueError(f"Tokenizer JSON must contain {required}; found {list(data)}")
        return cls(data["token_bytes"], data["merge_history"])

    def encode_piece(self, piece):
        ids = list(piece.encode("utf-8"))
        for left,right in self.merge_history:
            merged=[]; i=0
            while i < len(ids):
                if i+1 < len(ids) and ids[i] == left and ids[i+1] == right:
                    merged.append(256 + self.merge_history.index((left,right)))
                    i += 2
                else:
                    merged.append(ids[i]); i += 1
            ids=merged
        return ids

    def encode(self, text, add_eos=False):
        ids=[]
        for piece in self.pretokenizer.findall(text):
            ids.extend(self.encode_piece(piece))
        if add_eos: ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_eos=True):
        chunks=[]
        for idx in ids:
            idx=int(idx)
            if idx == self.eos_id and skip_eos: continue
            if idx not in self.itos_bytes: continue
            chunks.append(self.itos_bytes[idx])
        return b"".join(chunks).decode("utf-8", errors="replace")

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout, context_length):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads=n_heads; self.head_dim=d_model//n_heads
        self.qkv=nn.Linear(d_model,3*d_model); self.proj=nn.Linear(d_model,d_model)
        self.attn_drop=nn.Dropout(dropout); self.resid_drop=nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(context_length,context_length)).view(1,1,context_length,context_length))
    def forward(self,x):
        B,T,C=x.shape
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        def split(z): return z.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        q,k,v=map(split,(q,k,v))
        scores=(q @ k.transpose(-2,-1))/math.sqrt(self.head_dim)
        scores=scores.masked_fill(self.mask[:,:,:T,:T]==0,float("-inf")) # type: ignore
        weights=self.attn_drop(F.softmax(scores,dim=-1))
        out=weights @ v
        out=out.transpose(1,2).contiguous().view(B,T,C)
        return self.resid_drop(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self,d_model,hidden,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d_model,hidden),nn.GELU(),nn.Linear(hidden,d_model),nn.Dropout(dropout))
    def forward(self,x): return self.net(x)

class DecoderBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.ln1=nn.LayerNorm(cfg["d_model"])
        self.attn=CausalSelfAttention(cfg["d_model"],cfg["n_heads"],cfg["dropout"],cfg["context_length"])
        self.ln2=nn.LayerNorm(cfg["d_model"])
        self.ff=FeedForward(cfg["d_model"],cfg["ffn_hidden"],cfg["dropout"])
    def forward(self,x):
        x=x+self.attn(self.ln1(x))
        x=x+self.ff(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self,cfg=CONFIG):
        super().__init__()
        self.cfg=cfg
        self.token_embedding=nn.Embedding(cfg["vocab_size"],cfg["d_model"])
        self.position_embedding=nn.Embedding(cfg["context_length"],cfg["d_model"])
        self.drop=nn.Dropout(cfg["dropout"])
        self.blocks=nn.Sequential(*[DecoderBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_ln=nn.LayerNorm(cfg["d_model"])
        self.lm_head=nn.Linear(cfg["d_model"],cfg["vocab_size"],bias=False)
    def forward(self,idx,targets=None):
        B,T=idx.shape
        if T>self.cfg["context_length"]: raise ValueError("Sequence exceeds context length")
        pos=torch.arange(T,device=idx.device)
        x=self.drop(self.token_embedding(idx)+self.position_embedding(pos)[None,:,:])
        x=self.blocks(x); logits=self.lm_head(self.final_ln(x))
        loss=None
        if targets is not None:
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
        return logits,loss
    @torch.no_grad()
    def generate(self,idx,max_new_tokens,temperature=1.0,top_k=None,top_p=None,eos_id=512):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond=idx[:,-self.cfg["context_length"]:]
            logits,_=self(idx_cond); logits=logits[:,-1,:]/max(temperature,1e-5)
            if top_k is not None:
                k=min(top_k,logits.size(-1)); vals,_=torch.topk(logits,k)
                logits[logits<vals[:,-1,None]]=-float("inf")
            if top_p is not None and 0 < top_p < 1:
                sorted_logits,sorted_idx=torch.sort(logits,descending=True)
                probs=F.softmax(sorted_logits,dim=-1)
                remove=probs.cumsum(-1)-probs > top_p
                sorted_logits[remove]=-float("inf")
                logits=torch.full_like(logits,-float("inf")).scatter(1,sorted_idx,sorted_logits)
            probs=F.softmax(logits,dim=-1)
            next_id=torch.multinomial(probs,1)
            idx=torch.cat([idx,next_id],dim=1)
            if next_id.item()==eos_id: break
        return idx
