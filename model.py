"""
model.py
Full AASCEN architecture (Adaptive Aspect-Sentiment Co-Evolution Network).

Implements, exactly as described in Section 3 of the paper:
  - Dual-stream encoder with shared BERT backbone        (Section 3.2, Eq. 2-4)
  - Bidirectional co-evolution mechanism, K=3 iterations  (Section 3.3, Eq. 6-13)
        * sentiment-guided aspect refinement
        * aspect-constrained sentiment scoping
        * graph-enhanced propagation
        * iterative residual update
  - Domain-adaptive sparse Mixture-of-Experts            (Section 3.4, Eq. 14-20)
  - Consistency regularization (contrastive) objective   (Section 3.5, Eq. 21-22)
  - CRF aspect extraction head + sentiment head          (Section 3.6, Eq. 24-27)
  - Combined training objective                          (Section 3.7, Eq. 28-30)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

from config import ModelConfig, TrainConfig


# ===========================================================================
# Linear-chain CRF (Section 3.6.1, Eq. 25)
# ===========================================================================
class CRF(nn.Module):
    """Minimal linear-chain CRF for BIO aspect extraction."""

    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.01)
        self.start = nn.Parameter(torch.randn(num_tags) * 0.01)
        self.end = nn.Parameter(torch.randn(num_tags) * 0.01)

    def _forward_alg(self, feats, mask):
        B, L, T = feats.shape
        alpha = self.start.unsqueeze(0) + feats[:, 0]
        for t in range(1, L):
            emit = feats[:, t].unsqueeze(1)              # (B,1,T)
            trans = self.transitions.unsqueeze(0)         # (1,T,T)
            scores = alpha.unsqueeze(2) + trans + emit    # (B,T,T)
            new_alpha = torch.logsumexp(scores, dim=1)    # (B,T)
            m = mask[:, t].unsqueeze(1)
            alpha = torch.where(m.bool(), new_alpha, alpha)
        alpha = alpha + self.end.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)              # (B,)

    def _score(self, feats, tags, mask):
        B, L, T = feats.shape
        score = self.start[tags[:, 0]] + feats[torch.arange(B), 0, tags[:, 0]]
        for t in range(1, L):
            m = mask[:, t]
            emit = feats[torch.arange(B), t, tags[:, t]]
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            score = score + (emit + trans) * m
        last = mask.sum(1).long() - 1
        score = score + self.end[tags[torch.arange(B), last]]
        return score

    def neg_log_likelihood(self, feats, tags, mask):
        # tags with -100 are remapped to 0 and masked out
        safe_tags = tags.clone()
        safe_tags[safe_tags < 0] = 0
        forward = self._forward_alg(feats, mask)
        gold = self._score(feats, safe_tags, mask)
        return (forward - gold).mean()

    @torch.no_grad()
    def decode(self, feats, mask):
        """Viterbi decode -> list of best tag sequences."""
        B, L, T = feats.shape
        bp = torch.zeros(B, L, T, dtype=torch.long, device=feats.device)
        score = self.start.unsqueeze(0) + feats[:, 0]
        for t in range(1, L):
            scores = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            best, idx = scores.max(dim=1)
            score = best + feats[:, t]
            bp[:, t] = idx
        score = score + self.end.unsqueeze(0)
        best_last = score.argmax(dim=1)
        seqs = []
        for b in range(B):
            length = int(mask[b].sum().item())
            tag = best_last[b].item()
            seq = [tag]
            for t in range(length - 1, 0, -1):
                tag = bp[b, t, tag].item()
                seq.append(tag)
            seqs.append(seq[::-1])
        return seqs


# ===========================================================================
# Domain-Adaptive Mixture-of-Experts (Section 3.4, Eq. 14-20)
# ===========================================================================
class Expert(nn.Module):
    """Two-layer FFN expert with GeLU (Section 3.4.1, Eq. 14)."""

    def __init__(self, dim, ff_mult=ModelConfig.EXPERT_FF_MULT):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * ff_mult)
        self.fc2 = nn.Linear(dim * ff_mult, dim)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DomainAdaptiveMoE(nn.Module):
    """
    Sparse top-k Mixture-of-Experts with a learned gating network
    (Section 3.4.2-3.4.4). Returns the mixed output plus the load-balancing loss.
    """

    def __init__(self, dim, num_experts=ModelConfig.NUM_EXPERTS,
                 top_k=ModelConfig.TOP_K, gate_hidden=ModelConfig.GATE_HIDDEN,
                 noise_std=ModelConfig.GATE_NOISE_STD):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])
        # Gating network g(s) = W2 ReLU(W1 s + b1) + b2  (Section 3.4.2)
        self.gate = nn.Sequential(
            nn.Linear(dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, num_experts),
        )

    def forward(self, h):
        """
        h: (B, L, dim). Sentence representation = max-pool over tokens (Section 3.4.2).
        """
        B, L, D = h.shape
        sent_repr = h.max(dim=1).values                    # (B, D) max-pool
        logits = self.gate(sent_repr)                      # (B, E)
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std  # Eq. 16 noise

        # top-k selection with renormalized probabilities (Section 3.4.2 / Eq. 17-18)
        topv, topi = logits.topk(self.top_k, dim=-1)       # (B, k)
        topp = F.softmax(topv, dim=-1)                     # renormalized gates

        full_probs = F.softmax(logits, dim=-1)             # (B, E) for load balance

        out = torch.zeros_like(h)
        for slot in range(self.top_k):
            idx = topi[:, slot]                            # (B,)
            gate_w = topp[:, slot].view(B, 1, 1)           # (B,1,1)
            for e in range(self.num_experts):
                mask = (idx == e)
                if mask.any():
                    out[mask] += gate_w[mask] * self.experts[e](h[mask])

        # Load balancing loss (Section 3.4.4, Eq. 20): L = E * sum_e f_e * p_e
        with torch.no_grad():
            chosen = torch.zeros(B, self.num_experts, device=h.device)
            chosen.scatter_(1, topi, 1.0)
            f_e = chosen.mean(dim=0)                        # fraction routed
        p_e = full_probs.mean(dim=0)                       # avg gate prob
        balance_loss = self.num_experts * torch.sum(f_e * p_e)

        return out, balance_loss, full_probs


# ===========================================================================
# Bidirectional Co-Evolution block (Section 3.3, Eq. 6-13)
# ===========================================================================
class CoEvolutionBlock(nn.Module):
    """One co-evolution iteration: cross-attention both directions + graph conv + residual."""

    def __init__(self, dim, head_dim=ModelConfig.ATTN_HEAD_DIM):
        super().__init__()
        self.scale = head_dim ** 0.5

        # Sentiment-guided aspect refinement projections (Eq. 6)
        self.Wq_s2a = nn.Linear(dim, dim)
        self.Wk_s2a = nn.Linear(dim, dim)
        self.Wv_s2a = nn.Linear(dim, dim)

        # Aspect-constrained sentiment scoping projections (Eq. 8)
        self.Wq_a2s = nn.Linear(dim, dim)
        self.Wk_a2s = nn.Linear(dim, dim)
        self.Wv_a2s = nn.Linear(dim, dim)

        # Graph convolution projection (Eq. 11): W_g in R^{2d x d}
        self.Wg = nn.Linear(2 * dim, dim)

        # Learnable residual scalars alpha, beta (Eq. 12/13)
        self.alpha = nn.Parameter(torch.tensor(ModelConfig.ALPHA_INIT))
        self.beta = nn.Parameter(torch.tensor(ModelConfig.BETA_INIT))

        self.ln_a = nn.LayerNorm(dim)
        self.ln_s = nn.LayerNorm(dim)

    def forward(self, Ha, Hs, A_norm):
        # --- Sentiment-guided aspect refinement (Eq. 6-7) ---
        Qa = self.Wq_s2a(Ha)
        Ks = self.Wk_s2a(Hs)
        Vs = self.Wv_s2a(Hs)
        Ha_from_s = torch.softmax(Qa @ Ks.transpose(-1, -2) / self.scale, dim=-1) @ Vs

        # --- Aspect-constrained sentiment scoping (Eq. 8-9) ---
        Qs = self.Wq_a2s(Hs)
        Ka = self.Wk_a2s(Ha)
        Va = self.Wv_a2s(Ha)
        Hs_from_a = torch.softmax(Qs @ Ka.transpose(-1, -2) / self.scale, dim=-1) @ Va

        # --- Graph-enhanced propagation (Eq. 10-11) ---
        concat = torch.cat([Ha, Hs], dim=-1)               # (B,L,2d)
        Hg = F.gelu(A_norm @ self.Wg(concat))              # (B,L,d)

        # --- Iterative residual update (Eq. 12-13) ---
        d = Ha.size(-1)
        Ha_new = self.ln_a(Ha + self.alpha * Ha_from_s + self.beta * Hg)
        Hs_new = self.ln_s(Hs + self.alpha * Hs_from_a + self.beta * Hg)
        return Ha_new, Hs_new


# ===========================================================================
# Full AASCEN model
# ===========================================================================
class AASCEN(nn.Module):
    def __init__(self, cfg=ModelConfig,
                 use_coevolution=True, use_moe=True, use_graph=True,
                 coevolve_iters=None):
        super().__init__()
        self.cfg = cfg
        self.use_coevolution = use_coevolution
        self.use_moe = use_moe
        self.use_graph = use_graph
        self.K = coevolve_iters if coevolve_iters is not None else cfg.COEVOLVE_ITERS

        d_h, d = cfg.HIDDEN_DIM, cfg.PROJ_DIM

        # Shared backbone (Section 3.2, Eq. 2)
        self.bert = BertModel.from_pretrained(cfg.BACKBONE)

        # Dual-stream projections (Eq. 3-4)
        self.aspect_proj = nn.Sequential(nn.Linear(d_h, d), nn.GELU(), nn.LayerNorm(d))
        self.sent_proj = nn.Sequential(nn.Linear(d_h, d), nn.GELU(), nn.LayerNorm(d))

        # Co-evolution stack (shared weights across K iterations)
        self.coevolve = CoEvolutionBlock(d)

        # Domain-adaptive MoE (Section 3.4)
        if use_moe:
            self.moe = DomainAdaptiveMoE(d)

        # Output heads (Section 3.6)
        self.ate_proj = nn.Linear(d, cfg.NUM_ATE_LABELS)   # Eq. 24
        self.crf = CRF(cfg.NUM_ATE_LABELS)                 # Eq. 25
        self.sent_head = nn.Linear(d, cfg.NUM_SENTIMENT_CLASSES)  # Eq. 27

        self.dropout = nn.Dropout(cfg.DROPOUT)
        self.temp = cfg.CONSISTENCY_TEMP

    # -------------------------------------------------------------------
    def _build_adjacency(self, attention_mask):
        """
        Section 3.2, Eq. 5/10: a self-looped, symmetrically normalized adjacency.
        Without a parser we fall back to a token-window graph + self loops, then
        apply D^{-1/2} A D^{-1/2}. Real dependency edges can be injected here.
        """
        B, L = attention_mask.shape
        device = attention_mask.device
        A = torch.zeros(B, L, L, device=device)
        # window connectivity (adjacent tokens) + self loops
        for off in (-1, 0, 1):
            idx = torch.arange(L, device=device)
            j = (idx + off).clamp(0, L - 1)
            A[:, idx, j] = 1.0
        A = A * attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)
        A = A + torch.eye(L, device=device).unsqueeze(0)   # ensure self loops (i=j)
        deg = A.sum(-1).clamp(min=1e-6)
        dinv = deg.pow(-0.5)
        A_norm = dinv.unsqueeze(2) * A * dinv.unsqueeze(1)  # Eq. 10
        return A_norm

    # -------------------------------------------------------------------
    def encode(self, input_ids, attention_mask):
        """Run backbone + dual-stream + co-evolution + MoE. Returns Ha, Hs, balance_loss, gates."""
        H0 = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        H0 = self.dropout(H0)

        Ha = self.aspect_proj(H0)                           # Eq. 3
        Hs = self.sent_proj(H0)                             # Eq. 4

        if self.use_coevolution:
            A_norm = (self._build_adjacency(attention_mask) if self.use_graph
                      else torch.eye(input_ids.size(1), device=input_ids.device)
                      .unsqueeze(0).expand(input_ids.size(0), -1, -1))
            for _ in range(self.K):                         # K iterations (Eq. 1)
                Ha, Hs = self.coevolve(Ha, Hs, A_norm)

        balance_loss = torch.tensor(0.0, device=input_ids.device)
        gates = None
        if self.use_moe:
            moe_out, balance_loss, gates = self.moe(Ha)     # Eq. 19-20
            Ha = Ha + moe_out                               # additive MoE enhancement (Eq. 24)
            Hs = Hs + moe_out                               # shared enhancement (Eq. 26)

        return Ha, Hs, balance_loss, gates

    # -------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, ate_labels=None,
                aspect_starts=None, aspect_ends=None, aspect_sentiments=None,
                sent_label=None, aug_input_ids=None, aug_attention_mask=None):
        Ha, Hs, balance_loss, gates = self.encode(input_ids, attention_mask)

        # --- Aspect extraction emissions + CRF (Eq. 24-25) ---
        ate_emissions = self.ate_proj(Ha)
        crf_mask = attention_mask.clone()
        crf_mask[:, 0] = 1  # keep at least one valid step

        out = {"ate_emissions": ate_emissions, "gates": gates,
               "Ha": Ha, "Hs": Hs}

        # --- Sentiment classification over gold spans (Eq. 26-27) ---
        sent_logits_list, sent_targets = [], []
        if aspect_starts is not None:
            B = input_ids.size(0)
            for b in range(B):
                for k in range(aspect_starts.size(1)):
                    s, e, p = aspect_starts[b, k], aspect_ends[b, k], aspect_sentiments[b, k]
                    if s.item() < 0 or p.item() < 0:
                        continue
                    span = Hs[b, s:e + 1].mean(dim=0)        # pooled span (Eq. 26)
                    sent_logits_list.append(self.sent_head(span))
                    sent_targets.append(p)
        if sent_logits_list:
            out["sent_logits"] = torch.stack(sent_logits_list)
            out["sent_targets"] = torch.stack(sent_targets)

        # =================== Losses (Section 3.7) ===================
        if ate_labels is not None:
            losses = {}
            # L_ATE (Eq. 29) negative log-likelihood under CRF
            losses["ate"] = self.crf.neg_log_likelihood(ate_emissions, ate_labels, crf_mask)

            # L_ASC (Eq. 30) cross-entropy
            if "sent_logits" in out:
                losses["asc"] = F.cross_entropy(out["sent_logits"], out["sent_targets"])
            else:
                losses["asc"] = torch.tensor(0.0, device=input_ids.device)

            # L_consist (Section 3.5.2, Eq. 22): supervised contrastive over sentence repr
            losses["consist"] = self._consistency_loss(
                Hs, sent_label, aug_input_ids, aug_attention_mask, attention_mask)

            # L_balance (Eq. 20)
            losses["balance"] = balance_loss

            # Combined objective (Eq. 28)
            total = (losses["ate"]
                     + TrainConfig.LAMBDA_ASC * losses["asc"]
                     + TrainConfig.LAMBDA_CONSIST * losses["consist"]
                     + TrainConfig.LAMBDA_BALANCE * losses["balance"])
            losses["total"] = total
            out["losses"] = losses

        return out

    # -------------------------------------------------------------------
    def _consistency_loss(self, Hs, sent_label, aug_ids, aug_mask, attention_mask):
        """
        Supervised contrastive consistency loss (Eq. 21-22). Positive pairs share
        sentiment polarity; an augmented view (Section 3.5.3) is concatenated to
        strengthen syntactic invariance. Returns 0 if labels unavailable.
        """
        if sent_label is None:
            return torch.tensor(0.0, device=Hs.device)

        # sentence embedding = masked mean over tokens
        mask = attention_mask.unsqueeze(-1).float()
        z = (Hs * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        labels = sent_label

        if aug_ids is not None:
            Ha2, Hs2, _, _ = self.encode(aug_ids, aug_mask)
            m2 = aug_mask.unsqueeze(-1).float()
            z2 = (Hs2 * m2).sum(1) / m2.sum(1).clamp(min=1e-6)
            z = torch.cat([z, z2], dim=0)
            labels = torch.cat([labels, labels], dim=0)

        z = F.normalize(z, dim=-1)                          # cosine space (Eq. 21)
        sim = z @ z.t() / self.temp                         # (N,N)
        N = z.size(0)
        eye = torch.eye(N, device=z.device).bool()
        sim.masked_fill_(eye, -1e9)

        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_counts = pos_mask.sum(1).clamp(min=1)
        loss = -(log_prob * pos_mask).sum(1) / pos_counts
        # only average over anchors that actually have a positive pair
        valid = pos_mask.any(1)
        if valid.any():
            return loss[valid].mean()
        return torch.tensor(0.0, device=z.device)

    # -------------------------------------------------------------------
    @torch.no_grad()
    def predict_aspects(self, input_ids, attention_mask):
        """Viterbi-decode BIO aspect tags for inference."""
        Ha, _, _, _ = self.encode(input_ids, attention_mask)
        emissions = self.ate_proj(Ha)
        crf_mask = attention_mask.clone()
        crf_mask[:, 0] = 1
        return self.crf.decode(emissions, crf_mask)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = AASCEN()
    print("AASCEN trainable params (M): %.1f" % (count_parameters(m) / 1e6))
    ids = torch.randint(0, 30000, (2, 32))
    mask = torch.ones(2, 32, dtype=torch.long)
    out = m.predict_aspects(ids, mask)
    print("decoded sample lengths:", [len(s) for s in out])
