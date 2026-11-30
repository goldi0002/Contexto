"""Round 2 (adds a sparse-memory feed-forward option and a seed). Round 1: tiny char-level LM on Shakespeare. Standard causal transformer vs a gated linear-recurrence model (no attention).
Same width/depth, similar parameter count. Reports validation bits/char, ms/step, and analytic multiply-adds per token.
    python3 round2.py transformer|gated dense|sparse [steps] [seed]"""
import sys, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
kind = sys.argv[1]; ffn = sys.argv[2]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.manual_seed(seed); np.random.seed(seed)
T, D, L, B = 128, 128, 4, 32
txt = open('/tmp/shk.txt').read(); chars = sorted(set(txt)); V = len(chars); ix = {c: i for i, c in enumerate(chars)}
data = torch.tensor([ix[c] for c in txt]); n = int(.9 * len(data)); tr, va = data[:n], data[n:]
def batch(d, b):
    i = torch.randint(0, len(d) - T - 1, (b,)); return torch.stack([d[j:j+T] for j in i]), torch.stack([d[j+1:j+T+1] for j in i])

class MLP(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Linear(D, 4*D); s.b = nn.Linear(4*D, D)
    def forward(s, x): return s.b(F.gelu(s.a(x)))
NK, TOPK = 32, 16   # product-key memory: 32x32 = 1024 value vectors, each token reads only its top 16
class Sparse(nn.Module):
    def __init__(s):
        super().__init__(); s.q = nn.Linear(D, D); s.k1 = nn.Parameter(torch.randn(NK, D//2) * .1); s.k2 = nn.Parameter(torch.randn(NK, D//2) * .1)
        s.v = nn.Embedding(NK*NK, D); nn.init.normal_(s.v.weight, std=D**-.5)
    def forward(s, x):
        b, t, _ = x.shape; q = s.q(x).view(-1, D); q1, q2 = q[:, :D//2], q[:, D//2:]
        s1, i1 = (q1 @ s.k1.T).topk(TOPK, -1); s2, i2 = (q2 @ s.k2.T).topk(TOPK, -1)      # best 16 half-keys each
        sc = (s1[:, :, None] + s2[:, None, :]).view(-1, TOPK*TOPK); ix_ = (i1[:, :, None] * NK + i2[:, None, :]).view(-1, TOPK*TOPK)
        top, j = sc.topk(TOPK, -1); idx = ix_.gather(1, j)
        return F.embedding_bag(idx, s.v.weight, per_sample_weights=F.softmax(top, -1), mode='sum').view(b, t, D)
class Attn(nn.Module):
    def __init__(s): super().__init__(); s.qkv = nn.Linear(D, 3*D); s.o = nn.Linear(D, D); s.h = 4
    def forward(s, x):
        b, t, _ = x.shape; q, k, v = s.qkv(x).view(b, t, 3, s.h, D//s.h).permute(2, 0, 3, 1, 4)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D))
class Gated(nn.Module):   # h_t = a_t * h_{t-1} + (1-a_t) * v_t, per channel, computed in parallel with a log-space cumsum
    def __init__(s): super().__init__(); s.p = nn.Linear(D, 3*D); s.o = nn.Linear(D, D)
    def forward(s, x):
        a_, v, g = s.p(x).chunk(3, -1)
        loga = -0.1 * F.softplus(a_ + 1.0) ; loga = loga.clamp(min=-0.1)    # in [-0.1, 0): memory length ~10..inf
        A = torch.cumsum(loga, 1); u = (1 - loga.exp()) * v
        h = torch.exp(A) * torch.cumsum(torch.exp(-A) * u, 1)
        return s.o(h * torch.sigmoid(g))
class Block(nn.Module):
    def __init__(s, mix): super().__init__(); s.n1 = nn.LayerNorm(D); s.n2 = nn.LayerNorm(D); s.m = mix(); s.f = Sparse() if ffn == 'sparse' else MLP()
    def forward(s, x): x = x + s.m(s.n1(x)); return x + s.f(s.n2(x))
class LM(nn.Module):
    def __init__(s, mix):
        super().__init__(); s.e = nn.Embedding(V, D); s.p = nn.Embedding(T, D); s.bl = nn.ModuleList([Block(mix) for _ in range(L)]); s.n = nn.LayerNorm(D); s.h = nn.Linear(D, V, bias=False)
        s.kind = mix
    def forward(s, x):
        h = s.e(x) + (s.p(torch.arange(x.shape[1])) if s.kind is Attn else 0)
        for b in s.bl: h = b(h)
        return s.h(s.n(h))
m = LM(Attn if kind == 'transformer' else Gated)
P = sum(p.numel() for p in m.parameters())
# analytic multiply-adds per token (forward): all linear layers + attention score/mix for attention
ff = 8*D*D if ffn == 'dense' else D*D + 2*NK*(D//2) + TOPK*TOPK*2 + TOPK*D   # dense MLP vs query proj + half-key scores + combine + value reads
lin = L * (4*D*D + ff) + D*V
att = L * 2 * (T/2) * D if kind == 'transformer' else L * 6 * D    # avg context T/2 for attention; scan ~ few ops per channel
print(kind, ffn, 'params', P, 'mult-adds/token', lin + att, flush=True)
opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
t0 = time.time()
for st in range(steps):
    x, y = batch(tr, B); loss = F.cross_entropy(m(x).view(-1, V), y.view(-1)); opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    if st % 250 == 0: print(st, round(loss.item() / math.log(2), 3), 'bpc train', round(time.time() - t0), 's', flush=True)
ms = (time.time() - t0) / steps * 1000
m.eval()
with torch.no_grad(): vl = np.mean([F.cross_entropy(m(x).view(-1, V), y.view(-1)).item() for x, y in (batch(va, 64) for _ in range(30))])
print(kind, ffn, seed, 'VAL bits/char %.3f' % (vl / math.log(2)), 'train ms/step %.0f' % ms, flush=True)
