#!/usr/bin/env python3
"""Distill unified ERNIE-5.5 PHOTON EFP3 v3 adapter with Multi-Chunk DAgger + Non-Overfitting Diagonal HCA.

Fast GPU-resident DAgger design:
  - Deduplicates exact-teacher tensors (h_s1, dsa_t, hca_t) by doc basename across --data-dir rounds,
    storing multiple rollout coarse tensors (dsa_c_rounds, hca_c_rounds) per doc -> R1 + R2 fits in ~17.1 GB on 1x RTX 3090!
  - Gathers (h0, h1, h2, h3, hg, pc) ONCE per step and reuses across all DSA layers (~25s / 1,000 steps!)
  - --hca-mode {diag,zero,full} (default 'diag': ONLY 1,024 params/layer alpha_c[512] clamped [0.85,1.15] + b_out[512])
  - Explicit per-token L2 norm-ratio preservation loss + weight_decay=3e-2 to prevent multi-chunk drift.
"""
import argparse, glob, os, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = 4096
S = 4
DSA_OUT = 704
DSA_IN  = H + DSA_OUT  # 4800
DSA_HID = 2048
HCA_RANK = 128
HCA_OUT  = 512


def load_teacher_doc(path, coarse_only=False):
    with open(path, 'rb') as f:
        hdr = struct.unpack('<7I', f.read(28))
        magic, n_front, n_mid, C, S1, num_dsa, num_hca = hdr
        assert magic == 0x33445450, f"Bad magic {hex(magic)} in {path}"
        n_coarse = n_mid // C
        n_blk = n_mid // 128
        if coarse_only:
            f.seek(n_mid * S * H * 2, os.SEEK_CUR)
            h_s1 = None
        else:
            h_s1 = torch.from_numpy(np.frombuffer(f.read(n_mid * S * H * 2), dtype=np.uint16).copy()).view(torch.bfloat16).view(n_mid, S, H)
        dsa_t, dsa_c = [], []
        for _ in range(num_dsa):
            if coarse_only:
                f.seek(n_mid * DSA_OUT * 2, os.SEEK_CUR)
            else:
                t = torch.from_numpy(np.frombuffer(f.read(n_mid * DSA_OUT * 2), dtype=np.uint16).copy()).view(torch.bfloat16).view(n_mid, DSA_OUT)
                dsa_t.append(t)
            c = torch.from_numpy(np.frombuffer(f.read(n_coarse * DSA_OUT * 2), dtype=np.uint16).copy()).view(torch.bfloat16).view(n_coarse, DSA_OUT)
            dsa_c.append(c)
        hca_t, hca_c = [], []
        for _ in range(num_hca):
            if coarse_only:
                f.seek(n_blk * HCA_OUT * 2, os.SEEK_CUR)
            else:
                t = torch.from_numpy(np.frombuffer(f.read(n_blk * HCA_OUT * 2), dtype=np.uint16).copy()).view(torch.bfloat16).view(n_blk, HCA_OUT)
                hca_t.append(t)
            c = torch.from_numpy(np.frombuffer(f.read(n_blk * HCA_OUT * 2), dtype=np.uint16).copy()).view(torch.bfloat16).view(n_blk, HCA_OUT)
            hca_c.append(c)
    return {'n_front': n_front, 'n_mid': n_mid, 'C': C, 'S1': S1, 'num_dsa': num_dsa, 'num_hca': num_hca,
            'h_s1': h_s1, 'dsa_t': dsa_t, 'dsa_c_rounds': [dsa_c], 'hca_t': hca_t, 'hca_c_rounds': [hca_c], 'name': os.path.basename(path)}


class DsaSkipLayerEfp3(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.stream_w = nn.Parameter(torch.full((S, H), 0.25))
        self.norm_w = nn.Parameter(torch.ones(C, H))
        self.pos_bias = nn.Parameter(torch.zeros(C, H))
        self.conv_w = nn.Parameter(torch.zeros(4, H))
        self.diff_w = nn.Parameter(torch.zeros(H))
        self.c_norm_w = nn.Parameter(torch.ones(C, DSA_OUT))
        self.coarse_alpha = nn.Parameter(torch.full((C, 3), 0.55))
        self.w1 = nn.Parameter(torch.empty(DSA_HID, DSA_IN))
        self.b1 = nn.Parameter(torch.zeros(DSA_HID))
        self.w2 = nn.Parameter(torch.empty(DSA_OUT, DSA_HID))
        self.b2 = nn.Parameter(torch.zeros(DSA_OUT))
        nn.init.kaiming_uniform_(self.w1, a=5.0**0.5)
        nn.init.normal_(self.w2, std=0.01)

    def forward(self, h0, h1, h2, h3, h_group_mean, pc, coarse704):
        sw = self.stream_w.unsqueeze(0)
        v0 = (h0.float() * sw).sum(dim=1)
        v1 = (h1.float() * sw).sum(dim=1)
        v2 = (h2.float() * sw).sum(dim=1)
        v3 = (h3.float() * sw).sum(dim=1)
        hm = (h_group_mean * sw).sum(dim=1)

        x = (v0 + self.conv_w[0] * v3 + self.conv_w[1] * v2 + self.conv_w[2] * v1 + self.conv_w[3] * v0
             + self.diff_w * (v0 - hm) + self.pos_bias[pc])
        x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w[pc]

        xc = coarse704 * torch.rsqrt((coarse704 * coarse704).mean(dim=-1, keepdim=True) + 1e-6) * self.c_norm_w[pc]
        inp = torch.cat([x, xc], dim=-1)

        mid = F.silu(F.linear(inp.to(torch.bfloat16), self.w1.to(torch.bfloat16)).float() + self.b1)
        raw = F.linear(mid.to(torch.bfloat16), self.w2.to(torch.bfloat16)).float() + self.b2
        a = self.coarse_alpha[pc]
        pk = raw[:, :512]     + a[:, 0:1] * coarse704[:, :512]
        pp = raw[:, 512:576]  + a[:, 1:2] * coarse704[:, 512:576]
        pi = raw[:, 576:704]  + a[:, 2:3] * coarse704[:, 576:704]
        return pk, pp, pi


class HcaAdapterLayer(nn.Module):
    def __init__(self, mode='diag'):
        super().__init__()
        self.mode = mode
        self.alpha_c = nn.Parameter(torch.ones(HCA_OUT))
        self.wc_res = nn.Parameter(torch.zeros(HCA_OUT, HCA_OUT))
        self.wh_down = nn.Parameter(torch.zeros(HCA_RANK, H))
        self.wh_up = nn.Parameter(torch.zeros(HCA_OUT, HCA_RANK))
        self.b_out = nn.Parameter(torch.zeros(HCA_OUT))
        if mode == 'full':
            nn.init.kaiming_uniform_(self.wh_down, a=5.0**0.5)
        elif mode == 'diag':
            self.wc_res.requires_grad_(False)
            self.wh_down.requires_grad_(False)
            self.wh_up.requires_grad_(False)
        else:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, coarse, h_blk):
        if self.mode == 'zero':
            return coarse
        if self.mode == 'diag':
            ac = self.alpha_c.clamp(0.85, 1.15)
            return ac * coarse + self.b_out
        z = F.silu(F.linear(h_blk, self.wh_down))
        return self.alpha_c * coarse + F.linear(coarse, self.wc_res) + F.linear(z, self.wh_up) + self.b_out


def head_loss(pred, target):
    cos = F.cosine_similarity(pred, target, dim=-1).mean()
    mse = F.mse_loss(pred, target)
    tnorm = target.pow(2).mean().clamp_min(1e-6)
    rel_l1 = F.smooth_l1_loss(pred, target) / tnorm.sqrt()
    pn = pred.norm(dim=-1)
    tn = target.norm(dim=-1).clamp_min(1e-4)
    norm_pen = ((pn / tn) - 1.0).pow(2).mean()
    return (1.0 - cos) + 0.35 * (mse / tnorm) + 0.15 * rel_l1 + 0.15 * norm_pen, cos.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hca-mode', choices=['diag', 'zero', 'full'], default='diag')
    ap.add_argument('--dsa-steps', type=int, default=5000)
    ap.add_argument('--hca-steps', type=int, default=600)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--val-docs', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(42)

    # Load primary dir fully; merge subsequent DAgger rollout dirs by doc basename (reusing h_s1/dsa_t/hca_t!)
    base_paths = sorted(glob.glob(os.path.join(args.data_dir[0], 'doc_*.bin')))
    assert len(base_paths) >= args.val_docs + 2
    docs = [load_teacher_doc(p, coarse_only=False) for p in base_paths]
    by_name = {d['name']: d for d in docs}
    for extra_dir in args.data_dir[1:]:
        for p in sorted(glob.glob(os.path.join(extra_dir, 'doc_*.bin'))):
            bn = os.path.basename(p)
            if bn in by_name:
                ex = load_teacher_doc(p, coarse_only=True)
                by_name[bn]['dsa_c_rounds'].append(ex['dsa_c_rounds'][0])
                by_name[bn]['hca_c_rounds'].append(ex['hca_c_rounds'][0])

    C = docs[0]['C']
    S1 = docs[0]['S1']
    num_dsa = docs[0]['num_dsa']
    num_hca = docs[0]['num_hca']
    c_shift = {2: 1, 4: 2, 8: 3}[C]
    c_mask = C - 1
    dsa_layer_ids = [l for l in (7, 14, 21, 28, 35, 42) if l >= S1]
    assert len(dsa_layer_ids) == num_dsa

    train_docs = docs[:-args.val_docs]
    val_docs = docs[-args.val_docs:]
    n_rounds = len(docs[0]['dsa_c_rounds'])
    print(f"EFP3 DAgger (C={C}, S1=L0..L{S1-1}, hca={args.hca_mode}, {num_dsa} DSA + {num_hca} HCA): "
          f"{len(train_docs)} train, {len(val_docs)} val, {n_rounds} rollout round(s)", flush=True)

    # Preload ALL tensors directly onto GPU 0 (~17 GB for 16x24K + 2 rollout rounds!)
    for d in docs:
        d['h_s1'] = d['h_s1'].to(device, non_blocking=True)
        d['h_grp_mean'] = d['h_s1'].view(d['n_mid'] // C, C, S, H).float().mean(dim=1).to(torch.bfloat16)
        d['dsa_t'] = [x.to(device, non_blocking=True) for x in d['dsa_t']]
        d['dsa_c_rounds'] = [[x.to(device, non_blocking=True) for x in r] for r in d['dsa_c_rounds']]
        d['hca_t'] = [x.to(device, non_blocking=True) for x in d['hca_t']]
        d['hca_c_rounds'] = [[x.to(device, non_blocking=True) for x in r] for r in d['hca_c_rounds']]
    torch.cuda.synchronize()
    print(f"GPU VRAM preloaded: {torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)

    t0 = time.time()
    dsa_mods = nn.ModuleList([DsaSkipLayerEfp3(C).to(device) for _ in range(num_dsa)])
    opt = torch.optim.AdamW(dsa_mods.parameters(), lr=1.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dsa_steps, eta_min=8e-5)

    n_tr = len(train_docs)

    def gather_h(doc, t_idx):
        h = doc['h_s1']
        t0_i = t_idx
        t1_i = (t_idx - 1).clamp_min(0)
        t2_i = (t_idx - 2).clamp_min(0)
        t3_i = (t_idx - 3).clamp_min(0)
        m_i = t_idx >> c_shift
        pc = t_idx & c_mask
        return h[t0_i], h[t1_i], h[t2_i], h[t3_i], doc['h_grp_mean'][m_i].float(), m_i, pc

    best_val_ckv = [-1.0] * num_dsa
    best_dsa_sd = [None] * num_dsa

    for step in range(1, args.dsa_steps + 1):
        opt.zero_grad(set_to_none=True)
        di = torch.randint(0, n_tr, (1,)).item()
        doc = train_docs[di]
        # In DAgger multi-round mode, sample 70% from latest student rollout, 30% from Round 1!
        if len(doc['dsa_c_rounds']) > 1:
            r_idx = len(doc['dsa_c_rounds']) - 1 if (step % 10) >= 3 else 0
        else:
            r_idx = 0
        t_idx = torch.randint(0, doc['n_mid'], (args.batch,), device=device)
        h0, h1, h2, h3, hgm, m_i, pc = gather_h(doc, t_idx)
        tot_loss = 0.0
        for d in range(num_dsa):
            c704 = doc['dsa_c_rounds'][r_idx][d][m_i].float()
            tgt = doc['dsa_t'][d][t_idx].float()
            pk, pp, pi = dsa_mods[d](h0, h1, h2, h3, hgm, pc, c704)
            lk, _ = head_loss(pk, tgt[:, :512])
            lp, _ = head_loss(pp, tgt[:, 512:576])
            li, _ = head_loss(pi, tgt[:, 576:704])
            tot_loss = tot_loss + (0.60 * lk + 0.15 * lp + 0.25 * li)
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(dsa_mods.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == args.dsa_steps:
            with torch.no_grad():
                v_ck_list, v_kp_list, v_ik_list = [], [], []
                for d in range(num_dsa):
                    ck, cp, ci = 0.0, 0.0, 0.0
                    for vdoc in val_docs:
                        r_v = len(vdoc['dsa_c_rounds']) - 1  # validate on latest real student rollout!
                        vt_all = torch.arange(0, vdoc['n_mid'], 4, device=device)
                        n_va = len(vt_all)
                        for vo in range(0, n_va, 1024):
                            vt = vt_all[vo:vo + 1024]
                            w = len(vt) / n_va
                            h0, h1, h2, h3, hgm, m_i, pc = gather_h(vdoc, vt)
                            c704 = vdoc['dsa_c_rounds'][r_v][d][m_i].float()
                            tgt = vdoc['dsa_t'][d][vt].float()
                            pk, pp, pi = dsa_mods[d](h0, h1, h2, h3, hgm, pc, c704)
                            ck += w * F.cosine_similarity(pk, tgt[:, :512], dim=-1).mean().item()
                            cp += w * F.cosine_similarity(pp, tgt[:, 512:576], dim=-1).mean().item()
                            ci += w * F.cosine_similarity(pi, tgt[:, 576:704], dim=-1).mean().item()
                    ck /= len(val_docs); cp /= len(val_docs); ci /= len(val_docs)
                    v_ck_list.append(ck); v_kp_list.append(cp); v_ik_list.append(ci)
                    if ck > best_val_ckv[d]:
                        best_val_ckv[d] = ck
                        best_dsa_sd[d] = {k: v.detach().clone() for k, v in dsa_mods[d].state_dict().items()}
                if step % 1000 == 0 or step == args.dsa_steps:
                    print(f"[DSA step {step:4d}/{args.dsa_steps}] ({time.time()-t0:.1f}s) "
                          f"val c_kv={np.mean(v_ck_list):.4f} k_pe={np.mean(v_kp_list):.4f} idx_k={np.mean(v_ik_list):.4f} | "
                          f"best_ckv={[round(x,4) for x in best_val_ckv]}", flush=True)

    for d in range(num_dsa):
        if best_dsa_sd[d] is not None:
            dsa_mods[d].load_state_dict(best_dsa_sd[d])

    with torch.no_grad():
        mean_ck, mean_cp, mean_ci = [], [], []
        for d in range(num_dsa):
            ck, cp, ci, nr = 0.0, 0.0, 0.0, 0.0
            for vdoc in val_docs:
                r_v = len(vdoc['dsa_c_rounds']) - 1
                nm_v = vdoc['n_mid']
                for off in range(0, nm_v, 1024):
                    vt = torch.arange(off, min(off + 1024, nm_v), device=device)
                    w = len(vt) / nm_v
                    h0, h1, h2, h3, hgm, m_i, pc = gather_h(vdoc, vt)
                    c704 = vdoc['dsa_c_rounds'][r_v][d][m_i].float()
                    tgt = vdoc['dsa_t'][d][vt].float()
                    pk, pp, pi = dsa_mods[d](h0, h1, h2, h3, hgm, pc, c704)
                    ck += w * F.cosine_similarity(pk, tgt[:, :512], dim=-1).mean().item()
                    cp += w * F.cosine_similarity(pp, tgt[:, 512:576], dim=-1).mean().item()
                    ci += w * F.cosine_similarity(pi, tgt[:, 576:704], dim=-1).mean().item()
                    nr += w * (pk.norm(dim=-1) / tgt[:, :512].norm(dim=-1).clamp_min(1e-4)).mean().item()
            ck /= len(val_docs); cp /= len(val_docs); ci /= len(val_docs); nr /= len(val_docs)
            mean_ck.append(ck); mean_cp.append(cp); mean_ci.append(ci)
            print(f"  BEST DSA L{dsa_layer_ids[d]:2d} FULL VAL: c_kv={ck:.4f} (norm_ratio={nr:.3f}) k_pe={cp:.4f} idx_k={ci:.4f}", flush=True)
        print(f"  MEAN DSA FULL VAL (C={C}, S1={S1}): c_kv={np.mean(mean_ck):.4f} k_pe={np.mean(mean_cp):.4f} idx_k={np.mean(mean_ci):.4f}", flush=True)

    with torch.no_grad():
        cw_mean = torch.stack([m.stream_w.mean(dim=-1) for m in dsa_mods], dim=0).mean(dim=0)
        cw_frozen = cw_mean.view(1, 4, 1)

    # Free DSA tensors & optimizer before HCA stage (~7 GB VRAM freed!)
    del opt, sched, best_dsa_sd
    for d in docs:
        d.pop('h_grp_mean', None)
        d.pop('dsa_t', None)
        d.pop('dsa_c_rounds', None)
    torch.cuda.empty_cache()

    t1 = time.time()
    def get_hblk(dlist, repeat_rounds=False):
        if args.hca_mode != 'full':
            return None
        blks = []
        for doc in dlist:
            hb = (doc['h_s1'].float() * cw_frozen).sum(dim=1).view(doc['n_mid'] // 128, 128, H).mean(dim=1)
            reps = len(doc['hca_c_rounds']) if repeat_rounds else 1
            for _ in range(reps):
                blks.append(hb)
        return torch.cat(blks, dim=0)

    tr_hblk = get_hblk(train_docs, repeat_rounds=True)
    va_hblk = get_hblk(val_docs, repeat_rounds=False)
    hca_mods = nn.ModuleList([HcaAdapterLayer(mode=args.hca_mode).to(device) for _ in range(num_hca)])
    base_cos_all, opt_cos_all = [], []
    n_accepted = 0
    for h in range(num_hca):
        tr_c = torch.cat([rc[h] for d in train_docs for rc in d['hca_c_rounds']], dim=0).float()
        tr_t = torch.cat([d['hca_t'][h] for d in train_docs for _ in d['hca_c_rounds']], dim=0).float()
        va_c = torch.cat([d['hca_c_rounds'][-1][h] for d in val_docs], dim=0).float()
        va_t = torch.cat([d['hca_t'][h] for d in val_docs], dim=0).float()
        base_cos = F.cosine_similarity(va_c, va_t, dim=-1).mean().item()
        base_cos_all.append(base_cos)

        mod = hca_mods[h]
        if args.hca_mode == 'zero':
            opt_cos_all.append(base_cos)
            continue

        opt_h = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=2e-3, weight_decay=5e-2)
        sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=args.hca_steps, eta_min=1e-4)
        best_val, best_sd = -1.0, None
        for st in range(1, args.hca_steps + 1):
            opt_h.zero_grad(set_to_none=True)
            loss, _ = head_loss(mod(tr_c, tr_hblk), tr_t)
            if args.hca_mode == 'diag':
                loss = loss + 0.05 * (mod.alpha_c - 1.0).pow(2).mean() + 0.05 * mod.b_out.pow(2).mean()
            loss.backward(); opt_h.step(); sch_h.step()
            if args.hca_mode == 'diag':
                with torch.no_grad():
                    mod.alpha_c.clamp_(0.85, 1.15)
            if st % 100 == 0 or st == args.hca_steps:
                with torch.no_grad():
                    vc = F.cosine_similarity(mod(va_c, va_hblk), va_t, dim=-1).mean().item()
                    if vc > best_val:
                        best_val = vc
                        best_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        if best_val > base_cos + 0.001 and best_sd is not None:
            mod.load_state_dict(best_sd)
            opt_cos_all.append(best_val)
            n_accepted += 1
        else:
            with torch.no_grad():
                mod.alpha_c.fill_(1.0); mod.wc_res.zero_(); mod.wh_down.zero_(); mod.wh_up.zero_(); mod.b_out.zero_()
            opt_cos_all.append(base_cos)
    print(f"[HCA {num_hca}L mode={args.hca_mode} accepted={n_accepted}/{num_hca}] ({time.time()-t1:.1f}s) VAL c128 cos: "
          f"zero-shot={np.mean(base_cos_all):.4f} -> adapted={np.mean(opt_cos_all):.4f} "
          f"(min={np.min(opt_cos_all):.4f}, max={np.max(opt_cos_all):.4f})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(struct.pack('<4s12I', b'EFP3', 3, H, S, C, S1, num_dsa, num_hca, DSA_IN, DSA_HID, DSA_OUT, HCA_RANK, HCA_OUT))
        f.write(cw_mean.detach().cpu().numpy().astype(np.float32).tobytes())
        for d in range(num_dsa):
            m = dsa_mods[d]
            f.write(m.stream_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.norm_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.pos_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.conv_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.diff_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.c_norm_w.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.coarse_alpha.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.w1.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b1.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.w2.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b2.detach().cpu().numpy().astype(np.float32).tobytes())
        for h in range(num_hca):
            m = hca_mods[h]
            f.write(m.alpha_c.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(m.wc_res.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.wh_down.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.wh_up.detach().cpu().numpy().astype(np.float16).tobytes())
            f.write(m.b_out.detach().cpu().numpy().astype(np.float32).tobytes())
    os.chmod(args.out, 0o664)
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"EXPORTED EFP3 v3 (C={C}, S1={S1}, hca={args.hca_mode}) -> {args.out} ({sz_mb:.2f} MiB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
