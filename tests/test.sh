# 1. Kiểm tra ngân sách tham số (< 5M tại K=4) & chạy unit tests
python3 main.py inspect --device cuda:0 --amp
pytest tests -q

# 2. Kiểm định 4 bất biến toán học cốt lõi của SOMA v5.2 (tất cả phải ~0.00e+00 / < 1e-5)
python3 - << 'EOF'
import torch, yaml
from soma.core import SOMAConfig, SOMAOrganism
from soma.core.morphogenesis import bud_cell
from soma.core.cortex import HybridDAMFFN

torch.manual_seed(0)
cfg = SOMAConfig.from_dict(yaml.safe_load(open("configs/soma_v5_5m.yaml"))["model"])
m = SOMAOrganism(cfg).eval()

# (A) Strict causality (Selective Attention + DeltaNet + Episodic LSR2 + Hybrid DAM)
x1 = torch.randint(12, 500, (2, 64))
x2 = x1.clone(); x2[:, 32:] = torch.randint(12, 500, (2, 32))
with torch.no_grad():
    o1, o2 = m(x1, loops=4), m(x2, loops=4)
print(f"[1] Strict causality prefix diff : {(o1.logits[:, :32] - o2.logits[:, :32]).abs().max().item():.2e}")

# (B) Packed <BOS> document isolation across Selective Attention & Episodic LSR2
d1 = torch.randint(12, 500, (1, 96)); d1[0, 0] = 1; d1[0, 48] = 1
d2 = d1.clone(); d2[0, 1:48] = torch.randint(12, 500, (47,))
with torch.no_grad():
    p1, p2 = m(d1, loops=3, use_doc_mask=True), m(d2, loops=3, use_doc_mask=True)
print(f"[2] <BOS> doc2 isolation diff    : {(p1.logits[:, 48:] - p2.logits[:, 48:]).abs().max().item():.2e}")

# (C) Exact newborn invariance at Mitosis (K=1 -> K=2)
with torch.no_grad():
    before = m(x1, loops=3).logits
bud_cell(m, parent=0, mutation_std=0.02)
with torch.no_grad():
    after = m(x1, loops=3).logits
print(f"[3] Mitosis newborn diff (K=1->2): {(before - after).abs().max().item():.2e}")

# (D) Exact gradient match of HybridDAMFFN vs torch.autograd.grad(E_LSE + E_LSR2, u)
dam = HybridDAMFFN(64, n_memories=128, mode="hybrid")
u = torch.randn(2, 8, 64, requires_grad=True)
out_ana, e = dam(u, return_energy=True)
(auto_g,) = torch.autograd.grad(e.sum(), u)
expected = -torch.nn.functional.softplus(dam.raw_eta) * auto_g
print(f"[4] HybridDAM exact grad diff    : {(out_ana - expected).abs().max().item():.2e}")
EOF

# 3. Chạy Ablation SOMA v5.2 đối chiếu trực tiếp với v5.1 SwiGLU, LSE-only, no_selective và Transformer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 main.py ablate \
  --data-dir data/soma_v5_3k \
  --device cuda:0 --amp --compile \
  --variants full,no_selective,lse_only,swiglu_v51,swiglu_sel,no_episodic,transformer \
  --steps 2000 --batch-size 32 --seq-len 256 --seeds 1 \
  --out runs/v5_2_ablation.json