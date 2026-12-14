#!/usr/bin/env python3
"""Distill ERNIE-5.5 PHOTON v3 (EFP1) adapter on RTX 3090 from teacher dumps.

Reads /tmp/ernie_photon_teacher/doc_00.bin .. doc_{N-1}.bin
Trains:
  - collapse_w[4] + 6 DSA Skip-KV v3 MLPs (L7, L14, L21, L28, L35, L42; 704-dim out)
  - 34 deep HCA c128 residual adapters (L3..L42 non-DSA; 512-dim out)
Exports EFP1 v1 binary matching src/ernie55_photon.hpp/.cpp byte-for-byte.
"""
import argparse
import glob
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = 4096
S = 4
C = 8
N_DSA = 6
N_HCA_DEEP = 34
DSA_HID = 1024
DSA_OUT = 704
HCA_RANK = 128
HCA_OUT = 512


def load_teacher_doc(path):
    with open(path, 'rb') as f:
        magic, n_front, n_mid, comp = struct.unpack('<4I', f.read(16))
        assert magic == 0x31445450 and comp == C, f"Bad header in {path}"
        n_c = n_mid // C
        n_b = n_mid // 128
        h_l2 = np.frombuffer(f.read(n_mid * S * H * 2), dtype=np.uint16).reshape(n_mid, S, H).copy()
        dsa_t, dsa_c = [], []
        for _ in range(N_DSA):
            dsa_t.append(np.frombuffer(f.read(n_mid * DSA_OUT * 2), dtype=np.uint16).reshape(n_mid, DSA_OUT).copy())
            dsa_c.append(np.frombuffer(f.read(n_c * DSA_OUT * 2), dtype=np.uint16).reshape(n_c, DSA_OUT).copy())
        hca_t, hca_c = [], []
        for _ in range(N_HCA_DEEP):
            hca_t.append(np.frombuffer(f.read(n_b * HCA_OUT * 2), dtype=np.uint16).reshape(n_b, HCA_OUT).copy())
            hca_c.append(np.frombuffer(f.read(n_b * HCA_OUT * 2), dtype=np.uint16).reshape(n_b, HCA_OUT).copy())
    return {
        'n_mid': n_mid,
        'h_l2': torch.from_numpy(h_l2).view(torch.bfloat16),
        'dsa_t': [torch.from_numpy(x).view(torch.bfloat16) for x in dsa_t],
        'dsa_c': [torch.from_numpy(x).view(torch.bfloat16) for x in dsa_c],
        'hca_t': [torch.from_numpy(x).view(torch.bfloat16) for x in hca_t],
        'hca_c': [torch.from_numpy(x).view(torch.bfloat16) for x in hca_c],
    }


class DsaSkipLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(C, H))
        self.pos_bias = nn.Parameter(torch.zeros(C, H))
        self.conv_w = nn.Parameter(torch.zeros(4, H))
        self.diff_w = nn.Parameter(torch.zeros(H))
        self.coarse_alpha = nn.Parameter(torch.ones(C, 3))
        self.w1 = nn.Parameter(torch.empty(DSA_HID, H))
        self.b1 = nn.Parameter(torch.zeros(DSA_HID))
        self.w2 = nn.Parameter(torch.empty(DSA_OUT, DSA_HID))
        self.b2 = nn.Parameter(torch.zeros(DSA_OUT))
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.zeros_(self.w2)  # Start as exact coarse residual identity!

    def forward(self, h0, h1, h2, h3, h_mean, coarse704, p8):
        # h0..h3, h_mean: [B, H] fp32; coarse704: [B, 704] fp32; p8: [B] long
        x = (h0
             + self.conv_w[0] * h3 + self.conv_w[1] * h2 + self.conv_w[2] * h1 + self.conv_w[3] * h0
             + self.diff_w * (h0 - h_mean)
             + self.pos_bias[p8])
        rrms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x = x * rrms * self.norm_w[p8]
        # Use BF16 Tensor Cores for GEMMs, matching runtime bf16_wmma_gemm_bf16!
        mid = F.linear(x.to(torch.bfloat16), self.w1.to(torch.bfloat16)).float() + self.b1
        mid = F.silu(mid)
        raw = F.linear(mid.to(torch.bfloat16), self.w2.to(torch.bfloat16)).float() + self.b2
        al = self.coarse_alpha[p8]  # [B, 3]
        p_ckv = raw[:, :512]    + al[:, 0:1] * coarse704[:, :512]
        p_kpe = raw[:, 512:576] + al[:, 1:2] * coarse704[:, 512:576]
        p_idx = raw[:, 576:704] + al[:, 2:3] * coarse704[:, 576:704]
        return p_ckv, p_kpe, p_idx


class HcaAdapterLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha_c = nn.Parameter(torch.ones(HCA_OUT))
        self.wc_res = nn.Parameter(torch.zeros(HCA_OUT, HCA_OUT))
        self.wh_down = nn.Parameter(torch.empty(HCA_RANK, H))
        self.wh_up = nn.Parameter(torch.zeros(HCA_OUT, HCA_RANK))
        self.b_out = nn.Parameter(torch.zeros(HCA_OUT))
        nn.init.kaiming_uniform_(self.wh_down, a=math.sqrt(5))

    def forward(self, coarse512, h_blk):
        mid = F.silu(F.linear(h_blk, self.wh_down))
        return self.alpha_c * coarse512 + self.b_out + F.linear(coarse512, self.wc_res) + F.linear(mid, self.wh_up)


def head_loss(pred, target):
    diff = pred - target
    mse = diff.pow(2).mean()
    var = target.pow(2).mean().clamp_min(1e-6)
    cos = F.cosine_similarity(pred, target, dim=-1).mean()
    return mse / var + 0.15 * (1.0 - cos), cos.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='/tmp/ernie_photon_teacher')
    ap.add_argument('--out', default='/home/hawg/models/ERNIE-5.5-Flash-Preview-HTR-v3/photon_ernie55_v3.hfp')
    ap.add_argument('--dsa-steps', type=int, default=1400)
    ap.add_argument('--hca-steps', type=int, default=600)
    ap.add_argument('--batch-chunks', type=int, default=256)  # 256 * 8 = 2048 tokens/step
    args = ap.parse_args()

    device = torch.device('cuda')
    paths = sorted(glob.glob(os.path.join(args.data_dir, 'doc_*.bin')))
    assert len(paths) >= 4, f"Need >=4 teacher docs in {args.data_dir}, got {len(paths)}"
    print(f"Loading {len(paths)} teacher docs from {args.data_dir}...", flush=True)
    docs = [load_teacher_doc(p) for p in paths]
    n_val = 2
    train_docs = docs[:-n_val]
    val_docs = docs[-n_val:]
    print(f"Train docs: {len(train_docs)} ({sum(d['n_mid'] for d in train_docs)} toks) | "
          f"Val docs: {len(val_docs)} ({sum(d['n_mid'] for d in val_docs)} toks) — preloading BF16 to 3090 VRAM...", flush=True)
    for d in docs:
        d['h_l2'] = d['h_l2'].to(device, non_blocking=True)
        d['dsa_t'] = [x.to(device, non_blocking=True) for x in d['dsa_t']]
        d['dsa_c'] = [x.to(device, non_blocking=True) for x in d['dsa_c']]
        d['hca_t'] = [x.to(device, non_blocking=True) for x in d['hca_t']]
        d['hca_c'] = [x.to(device, non_blocking=True) for x in d['hca_c']]
    torch.cuda.synchronize()
    print(f"VRAM preloaded ({torch.cuda.memory_allocated()/1e9:.2f} GB)!", flush=True)

    # ---- Phase 1: Train collapse_w[4] + all 6 DSA Skip-KV v3 layers jointly ----
    t0 = time.time()
    collapse_w = nn.Parameter(torch.full((4,), 0.25, device=device))
    dsa_mods = nn.ModuleList([DsaSkipLayer().to(device) for _ in range(N_DSA)])
    opt = torch.optim.AdamW([{'params': [collapse_w], 'lr': 2e-3, 'weight_decay': 0.0},
                             {'params': dsa_mods.parameters(), 'lr': 1.5e-3, 'weight_decay': 1e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dsa_steps, eta_min=1e-4)

    # Pre-index chunks across train docs
    rng = np.random.default_rng(123)
    n_mid0 = train_docs[0]['n_mid']
    n_chunks_per_doc = n_mid0 // C

    for step in range(1, args.dsa_steps + 1):
        # Sample contiguous mini-batch of chunks from a random train doc (fast GPU transfer & causal conv exact!)
        di = int(rng.integers(0, len(train_docs)))
        doc = train_docs[di]
        c_idx = torch.randint(0, n_chunks_per_doc, (args.batch_chunks,), device=device)
        offs = torch.arange(C, device=device)
        t_idx = (c_idx[:, None] * C + offs[None, :]).reshape(-1)
        t1 = (t_idx - 1).clamp_min(0)
        t2 = (t_idx - 2).clamp_min(0)
        t3 = (t_idx - 3).clamp_min(0)
        c_rep = c_idx.repeat_interleave(C)
        p8 = t_idx & 7

        h0_4 = doc['h_l2'][t_idx].float()
        h1_4 = doc['h_l2'][t1].float()
        h2_4 = doc['h_l2'][t2].float()
        h3_4 = doc['h_l2'][t3].float()

        cw = collapse_w.view(1, 4, 1)
        h0 = (h0_4 * cw).sum(dim=1)
        h1 = (h1_4 * cw).sum(dim=1)
        h2 = (h2_4 * cw).sum(dim=1)
        h3 = (h3_4 * cw).sum(dim=1)
        h_mean = h0.view(args.batch_chunks, C, H).mean(dim=1).repeat_interleave(C, dim=0)

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for d in range(N_DSA):
            tgt = doc['dsa_t'][d][t_idx].float()
            crs = doc['dsa_c'][d][c_rep].float()
            pk, pp, pi = dsa_mods[d](h0, h1, h2, h3, h_mean, crs, p8)
            lk, _ = head_loss(pk, tgt[:, :512])
            lp, _ = head_loss(pp, tgt[:, 512:576])
            li, _ = head_loss(pi, tgt[:, 576:704])
            tot_loss = tot_loss + (lk + lp + li)
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(dsa_mods.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 800 == 0 or step == args.dsa_steps:
            with torch.no_grad():
                ck_s = cp_s = ci_s = 0.0
                for vdoc in val_docs:
                    vN = vdoc['n_mid']
                    # Evaluate full val doc in 2048-tok slices
                    v_h = (vdoc['h_l2'].float() * collapse_w.view(1, 4, 1)).sum(dim=1)
                    v_hm = v_h.view(vN // C, C, H).mean(dim=1)
                    for d in range(N_DSA):
                        c_k, c_p, c_i = [], [], []
                        for off in range(0, vN, 2048):
                            e = min(vN, off + 2048)
                            idx = torch.arange(off, e, device=device)
                            h0v = v_h[idx]
                            h1v = v_h[(idx - 1).clamp_min(0)]
                            h2v = v_h[(idx - 2).clamp_min(0)]
                            h3v = v_h[(idx - 3).clamp_min(0)]
                            hmv = v_hm[idx // C]
                            crv = vdoc['dsa_c'][d][idx // C].float()
                            tgv = vdoc['dsa_t'][d][off:e].float()
                            pk, pp, pi = dsa_mods[d](h0v, h1v, h2v, h3v, hmv, crv, idx & 7)
                            c_k.append(F.cosine_similarity(pk, tgv[:, :512], dim=-1).mean().item())
                            c_p.append(F.cosine_similarity(pp, tgv[:, 512:576], dim=-1).mean().item())
                            c_i.append(F.cosine_similarity(pi, tgv[:, 576:704], dim=-1).mean().item())
                        ck_s += np.mean(c_k); cp_s += np.mean(c_p); ci_s += np.mean(c_i)
                denom = len(val_docs) * N_DSA
                print(f"[DSA step {step:4d}/{args.dsa_steps}] ({time.time()-t0:5.1f}s) loss={tot_loss.item():.3f} | "
                      f"VAL cos: c_kv={ck_s/denom:.4f} k_pe={cp_s/denom:.4f} idx_k={ci_s/denom:.4f} | "
                      f"cw={[round(x,3) for x in collapse_w.detach().cpu().tolist()]}", flush=True)

    # Print per-layer DSA val cosine
    with torch.no_grad():
        for d in range(N_DSA):
            ck = cp = ci = 0.0
            for vdoc in val_docs:
                vN = vdoc['n_mid']
                v_h = (vdoc['h_l2'].float() * collapse_w.view(1, 4, 1)).sum(dim=1)
                v_hm = v_h.view(vN // C, C, H).mean(dim=1)
                idx = torch.arange(vN, device=device)
                pk, pp, pi = dsa_mods[d](v_h[idx], v_h[(idx-1).clamp_min(0)], v_h[(idx-2).clamp_min(0)],
                                         v_h[(idx-3).clamp_min(0)], v_hm[idx // C],
                                         vdoc['dsa_c'][d][idx // C].float(), idx & 7)
                tgv = vdoc['dsa_t'][d].to(device, dtype=torch.float32)
                ck += F.cosine_similarity(pk, tgv[:, :512], dim=-1).mean().item()
                cp += F.cosine_similarity(pp, tgv[:, 512:576], dim=-1).mean().item()
                ci += F.cosine_similarity(pi, tgv[:, 576:704], dim=-1).mean().item()
            print(f"  DSA L{[7,14,21,28,35,42][d]:2d} VAL cos: c_kv={ck/len(val_docs):.4f} "
                  f"k_pe={cp/len(val_docs):.4f} idx_k={ci/len(val_docs):.4f}", flush=True)

    # ---- Phase 2: Train 34 deep HCA c128 residual adapters with frozen collapse_w ----
    t1 = time.time()
    cw_frozen = collapse_w.detach().view(1, 4, 1)
    def get_hblk(dlist):
        blks = []
        for doc in dlist:
            hb = (doc['h_l2'].float() * cw_frozen).sum(dim=1)  # [N_mid, H]
            blks.append(hb.view(doc['n_mid'] // 128, 128, H).mean(dim=1))
        return torch.cat(blks, dim=0)

    tr_hblk = get_hblk(train_docs)
    va_hblk = get_hblk(val_docs)
    hca_mods = nn.ModuleList([HcaAdapterLayer().to(device) for _ in range(N_HCA_DEEP)])
    base_cos_all, opt_cos_all = [], []
    for h in range(N_HCA_DEEP):
        tr_c = torch.cat([d['hca_c'][h] for d in train_docs], dim=0).to(device, dtype=torch.float32)
        tr_t = torch.cat([d['hca_t'][h] for d in train_docs], dim=0).to(device, dtype=torch.float32)
        va_c = torch.cat([d['hca_c'][h] for d in val_docs], dim=0).to(device, dtype=torch.float32)
        va_t = torch.cat([d['hca_t'][h] for d in val_docs], dim=0).to(device, dtype=torch.float32)
        base_cos = F.cosine_similarity(va_c, va_t, dim=-1).mean().item()
        base_cos_all.append(base_cos)

        mod = hca_mods[h]
        opt_h = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=2e-2)
        sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=args.hca_steps, eta_min=1e-4)
        best_val = -1.0
        best_sd = None
        for st in range(1, args.hca_steps + 1):
            opt_h.zero_grad(set_to_none=True)
            pred = mod(tr_c, tr_hblk)
            loss, _ = head_loss(pred, tr_t)
            loss.backward()
            opt_h.step()
            sch_h.step()
            if st % 100 == 0 or st == args.hca_steps:
                with torch.no_grad():
                    vp = mod(va_c, va_hblk)
                    vc = F.cosine_similarity(vp, va_t, dim=-1).mean().item()
                    if vc > best_val:
                        best_val = vc
                        best_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        if best_val > base_cos and best_sd is not None:
            mod.load_state_dict(best_sd)
            opt_cos_all.append(best_val)
        else:
            # Keep exact identity if coarse pool already beat adapter on val
            with torch.no_grad():
                mod.alpha_c.fill_(1.0); mod.wc_res.zero_(); mod.wh_up.zero_(); mod.b_out.zero_()
            opt_cos_all.append(base_cos)
    print(f"[HCA 34L] ({time.time()-t1:.1f}s) VAL c128 cos: zero-shot={np.mean(base_cos_all):.4f} -> "
          f"adapted={np.mean(opt_cos_all):.4f} (min={np.min(opt_cos_all):.4f}, max={np.max(opt_cos_all):.4f})", flush=True)

    # ---- Phase 3: Export EFP1 v1 binary ----
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(struct.pack('<4s10I', b'EFP1', 1, H, S, C, N_DSA, N_HCA_DEEP, DSA_HID, DSA_OUT, HCA_RANK, HCA_OUT))
        f.write(collapse_w.detach().cpu().numpy().astype(np.float32).tobytes())
        for d in range(N_DSA):
            m = dsa_mods[d]
            f.write(m.norm_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.pos_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.conv_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.diff_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.coarse_alpha.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.w1.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b1.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.w2.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b2.detach().cpu().numpy().astype(np.float32).tobytes())
        for h in range(N_HCA_DEEP):
            m = hca_mods[h]
            f.write(m.alpha_c.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.wc_res.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.wh_down.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.wh_up.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b_out.detach().cpu().numpy().astype(np.float32).tobytes())
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"EXPORTED EFP1 v1 adapter -> {args.out} ({sz_mb:.2f} MiB) in {time.time()-t0:.1f}s total!", flush=True)


if __name__ == '__main__':
    main()
