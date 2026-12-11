#!/usr/bin/env python3
"""
Generator for Bundle P35 v3:
  1) dsa_idx_score_bf16_top8_u16_p35:
     8-wave BN=32 double-buffered interleaved BF16 WMMA DSA indexer score,
     writing monotonic RTZ ordered-FP16 U16 scores (10-bit mantissa = 8x sharper than BF16!)
     via ONE v_cvt_pk_rtz_f16_f32 + 5-op SWAR sign-flip + ONE packed b32 store
     per tile for BOTH tokens (ta & tb), 64B cacheline-aligned stride, dead mloop removed!
  2) dsa_idx_topk2048_u16_p35:
     2-pass exact TopK-2048 over U16 ordered-FP16 scores (12,592 B LDS = 5 WGs/WGP = 40 waves/WGP!):
       - Pass 0: 2-way replicated 10-bit FP16 MSB histogram (1S+5E+4M = 16 bins/octave),
         zeroed in 2 ds_write_b128, scanned via 2 ds_read_b128, 2048 keys/iter via global_load_b128!
       - Pass 1: BATCHED 1-atomic-per-8-keys (8x fewer ds_add_rtn stalls!) emitting
         k10 > th10 -> sout[0..2047] and stashing k10 == th10 -> stash[0..1023] + hist6[64]!
       - Finalize: wave-0 64-bin descending scan of hist6 -> th6, rem6;
         fast path (cnt_eq <= 1024): 0-DRAM-read LDS stash emit;
         fallback (cnt_eq > 1024): exact U16 re-scan for 100% tie exactness!
       - Coalesced writeout of sout[0..topk-1] + SWA tail + -1 padding.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P27_PATH = os.path.join(ROOT, "kernels", "ernie_dsa_idx_p27.loom")
OUT_PATH = os.path.join(ROOT, "kernels", "ernie_dsa_idx_p35.loom")


def build_score_kernel() -> str:
    with open(P27_PATH) as f:
        lines = f.read().splitlines()

    out = []
    out.append("// Bundle P35 v3: MALL-Resident U16 Ordered-FP16 DSA Indexer Score + 5-WG/WGP Batched 2-Pass TopK-2048 (gfx1151)")
    out.append("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    out.append("")
    out.append("low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_dsa_idx_score_bf16_top8_u16_p35(")
    out.append("    %tid: reg<amdgpu.vgpr>,")
    out.append("    %split: reg<amdgpu.sgpr>,")
    out.append("    %tblk: reg<amdgpu.sgpr>,")
    out.append("    %q_base: reg<amdgpu.sgpr x2>,")
    out.append("    %kbf16_base: reg<amdgpu.sgpr x2>,")
    out.append("    %ksc_base: reg<amdgpu.sgpr x2>,")
    out.append("    %hids_base: reg<amdgpu.sgpr x2>,")
    out.append("    %wsel_base: reg<amdgpu.sgpr x2>,")
    out.append("    %keylens_base: reg<amdgpu.sgpr x2>,")
    out.append("    %scores_base: reg<amdgpu.sgpr x2>,")
    out.append("    %T_dim: reg<amdgpu.sgpr>,")
    out.append("    %max_keys: reg<amdgpu.sgpr>,")
    out.append("    %tiles_per_split: reg<amdgpu.sgpr>,")
    out.append("    %score_stride: reg<amdgpu.sgpr>) asm {")

    for idx in range(17, 132):
        ln = lines[idx]
        if "%c_ninf =" in ln:
            out.append("  %c_ninf = v_mov_b32 4286578688")
            continue
        if "%out_row_b =" in ln:
            out.append("  %out_row_b = s_lshl_b32 %score_stride, %s_1")
            continue
        if "%out_tb_s =" in ln:
            out.append(ln)
            out.append("  %out_ta_v = v_mov_b32_copy %out_ta_s")
            out.append("  %out_tb_v = v_mov_b32_copy %out_tb_s")
            out.append("  %out_ab_v = v_cndmask_b32 %out_ta_v, %out_tb_v, %is_hi16")
            out.append("  %out_base_v = v_add_u32 %out_ab_v, %l16_x4")
            continue
        out.append(ln)

    for idx in range(132, 484):
        ln = lines[idx]
        ln = ln.replace("^mask_loop_entry", "^ret")
        out.append(ln)

    out.extend([
        "  %vld_a = s_cmp_lt_u32 %ta_s, %T_dim",
        "  low.cond_br %vld_a, ^st_ab, ^dn_ab : reg<amdgpu.scc>",
        "^st_ab:",
        "  %ev_addr = v_lshlrev_b32_src0_inline %l16_x4, 1",
        "  %c_4_ep = v_mov_b32 4",
        "  %od_addr = v_add_u32 %ev_addr, %c_4_ep",
        "  %sa_ev = ds_bpermute_b32 %ev_addr, %sa_fin",
        "  %sa_od = ds_bpermute_b32 %od_addr, %sa_fin",
        "  %sb_ev = ds_bpermute_b32 %ev_addr, %sb_fin",
        "  %sb_od = ds_bpermute_b32 %od_addr, %sb_fin",
        "  %ev_ab = v_cndmask_b32 %sa_ev, %sb_ev, %is_hi16",
        "  %od_ab = v_cndmask_b32 %sa_od, %sb_od, %is_hi16",
        "  %pk_f16 = v_cvt_pk_rtz_f16_f32 %ev_ab, %od_ab",
        "  %c_sgn2 = v_mov_b32 2147516416",
        "  %pk_sgn = v_and_b32 %pk_f16, %c_sgn2",
        "  %pk_s15 = v_lshrrev_b32_src0_inline %pk_sgn, 15",
        "  %pk_fill = v_sub_nc_u32 %pk_sgn, %pk_s15",
        "  %pk_fmk = v_or_b32 %pk_fill, %c_sgn2",
        "  %pk_ord = v_xor_b32 %pk_f16, %pk_fmk",
        "  %n0_x2_s = s_lshl_b32 %n0_s, %s_1",
        "  %n0_x2_v = v_mov_b32_copy %n0_x2_s",
        "  %oad_ab = v_add_u32 %out_base_v, %n0_x2_v",
        "  global_store_b32_saddr %oad_ab, %pk_ord, %scores_base",
        "  low.br ^dn_ab",
        "^dn_ab:",
        "  low.cond_br %has_next, ^commit_nxt, ^ret : reg<amdgpu.scc>",
        "^commit_nxt:",
        "  %nxt_off_v = v_mov_b32_copy %nxt_off",
        "  %k_wr_nxt = v_add_u32 %k_wr_base0, %nxt_off_v",
        "  %ksc_wr_nxt = v_add_u32 %ksc_wr_ad0, %nxt_off_v",
        "  ds_write_b32 %ksc_wr_nxt, %pf_sc {offset = 8704}",
        "  ds_write_b128 %k_wr_nxt, %pf_k0",
        "  ds_write_b128 %k_wr_nxt, %pf_k1 {offset = 16}",
        "  s_barrier",
        "  low.br ^aloop(%ti_next: reg<amdgpu.sgpr>, %nxt_off: reg<amdgpu.sgpr>)",
        "^ret:",
        "  return",
        "}",
        "",
        'kernel.def export("dsa_idx_score_bf16_top8_u16_p35") @dsa_idx_score_bf16_top8_u16_p35(%n_splits: index, %n_tblk: index) {',
        "  %one = index.constant 1 : index",
        "  %b256 = index.constant 256 : index",
        "  kernel.launch.config workgroups(%n_splits, %n_tblk, %one) workgroup_size(%b256, %one, %one) : index",
        "} launch(%q: buffer, %kbf16: buffer, %ksc: buffer, %hids: buffer, %wsel: buffer, %keylens: buffer, %scores: buffer, %T: i32, %max_keys: i32, %tps: i32, %score_stride: i32) {",
        "  %tid = kernel.workitem.id<x> : index",
        "  %bx = kernel.workgroup.id<x> : index",
        "  %by = kernel.workgroup.id<y> : index",
        "  %t32 = index.cast %tid : index to i32",
        "  %bx32 = index.cast %bx : index to i32",
        "  %by32 = index.cast %by : index to i32",
        "  %tv = vector.splat %t32 : vector<1xi32>",
        "  low.invoke @w_dsa_idx_score_bf16_top8_u16_p35(%tv, %bx32, %by32, %q, %kbf16, %ksc, %hids, %wsel, %keylens, %scores, %T, %max_keys, %tps, %score_stride)",
        "      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)",
        "  kernel.return",
        "}",
        "",
    ])
    return "\n".join(out)


def emit_p1_single(lines, pfx, ord_v, k10_v, kidx_v, inb_mask):
    """Single-element Pass 1 helper for the tail loop (<= 2047 keys)."""
    lines.append(f"  %{pfx}_gtm0 = v_cmp_gt_u32 %{k10_v}, %th10_v")
    lines.append(f"  %{pfx}_gtm = s_and_b64 %{pfx}_gtm0, %{inb_mask}")
    lines.append(f"  %{pfx}_gtlo = slice %{pfx}_gtm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    lines.append(f"  %{pfx}_hasgt = s_cmp_gt_u32 %{pfx}_gtlo, %s_0")
    lines.append(f"  low.cond_br %{pfx}_hasgt, ^{pfx}_gt, ^{pfx}_ckeq : reg<amdgpu.scc>")
    lines.append(f"^{pfx}_gt:")
    lines.append(f"  %{pfx}_gcnt = s_bcnt1_i32_b32 %{pfx}_gtlo")
    lines.append(f"  %{pfx}_gcntv = v_mov_b32_copy %{pfx}_gcnt")
    lines.append(f"  %{pfx}_ginc = v_cndmask_b32 %zero_v, %{pfx}_gcntv, %is_l0")
    lines.append(f"  %{pfx}_gold = ds_add_rtn_u32 %ad_l0_gt, %{pfx}_ginc")
    lines.append(f"  %{pfx}_gbs = v_readfirstlane_b32 %{pfx}_gold")
    lines.append(f"  %{pfx}_gbv = v_mov_b32_copy %{pfx}_gbs")
    lines.append(f"  %{pfx}_gmv = v_mov_b32_copy %{pfx}_gtlo")
    lines.append(f"  %{pfx}_gpre = v_and_b32 %{pfx}_gmv, %lane_lo_mask")
    lines.append(f"  %{pfx}_grk = v_bcnt_u32_b32 %{pfx}_gpre, %zero_v")
    lines.append(f"  %{pfx}_gpos = v_add_u32 %{pfx}_gbv, %{pfx}_grk")
    lines.append(f"  %{pfx}_gpx4 = v_lshlrev_b32_src0_inline %{pfx}_gpos, 2")
    lines.append(f"  %{pfx}_gwad0 = v_add_u32 %lds_base, %{pfx}_gpx4")
    lines.append(f"  %{pfx}_gwad = v_cndmask_b32 %ad_dummy_sout, %{pfx}_gwad0, %{pfx}_gtm")
    lines.append(f"  ds_write_b32 %{pfx}_gwad, %{kidx_v}")
    lines.append(f"  low.br ^{pfx}_ckeq")
    lines.append(f"^{pfx}_ckeq:")
    lines.append(f"  %{pfx}_eqm0 = v_cmp_eq_i32 %{k10_v}, %th10_v")
    lines.append(f"  %{pfx}_eqm = s_and_b64 %{pfx}_eqm0, %{inb_mask}")
    lines.append(f"  %{pfx}_eqlo = slice %{pfx}_eqm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    lines.append(f"  %{pfx}_haseq = s_cmp_gt_u32 %{pfx}_eqlo, %s_0")
    lines.append(f"  low.cond_br %{pfx}_haseq, ^{pfx}_eq, ^{pfx}_dn : reg<amdgpu.scc>")
    lines.append(f"^{pfx}_eq:")
    lines.append(f"  %{pfx}_lsb6 = v_and_b32 %{ord_v}, %c_63")
    lines.append(f"  %{pfx}_h6x4 = v_lshlrev_b32_src0_inline %{pfx}_lsb6, 2")
    lines.append(f"  %{pfx}_h6ad = v_add_u32 %ad_hist6, %{pfx}_h6x4")
    lines.append(f"  %{pfx}_h6inc = v_cndmask_b32 %zero_v, %c_1, %{pfx}_eqm")
    lines.append(f"  ds_add_u32 %{pfx}_h6ad, %{pfx}_h6inc")
    lines.append(f"  %{pfx}_ecnt = s_bcnt1_i32_b32 %{pfx}_eqlo")
    lines.append(f"  %{pfx}_ecntv = v_mov_b32_copy %{pfx}_ecnt")
    lines.append(f"  %{pfx}_einc = v_cndmask_b32 %zero_v, %{pfx}_ecntv, %is_l0")
    lines.append(f"  %{pfx}_eold = ds_add_rtn_u32 %ad_l0_eq, %{pfx}_einc")
    lines.append(f"  %{pfx}_ebs = v_readfirstlane_b32 %{pfx}_eold")
    lines.append(f"  %{pfx}_ebv = v_mov_b32_copy %{pfx}_ebs")
    lines.append(f"  %{pfx}_emv = v_mov_b32_copy %{pfx}_eqlo")
    lines.append(f"  %{pfx}_epre = v_and_b32 %{pfx}_emv, %lane_lo_mask")
    lines.append(f"  %{pfx}_erk = v_bcnt_u32_b32 %{pfx}_epre, %zero_v")
    lines.append(f"  %{pfx}_epos = v_add_u32 %{pfx}_ebv, %{pfx}_erk")
    lines.append(f"  %{pfx}_efit = v_cmp_lt_u32 %{pfx}_epos, %c_1024")
    lines.append(f"  %{pfx}_een = s_and_b64 %{pfx}_eqm, %{pfx}_efit")
    lines.append(f"  %{pfx}_sh24 = v_lshlrev_b32_src0_inline %{pfx}_lsb6, 24")
    lines.append(f"  %{pfx}_pk = v_or_b32 %{pfx}_sh24, %{kidx_v}")
    lines.append(f"  %{pfx}_spx4 = v_lshlrev_b32_src0_inline %{pfx}_epos, 2")
    lines.append(f"  %{pfx}_swad0 = v_add_u32 %ad_stash, %{pfx}_spx4")
    lines.append(f"  %{pfx}_swad = v_cndmask_b32 %ad_dummy_sout, %{pfx}_swad0, %{pfx}_een")
    lines.append(f"  ds_write_b32 %{pfx}_swad, %{pfx}_pk")
    lines.append(f"  low.br ^{pfx}_dn")
    lines.append(f"^{pfx}_dn:")


def emit_fb_elem(lines, pfx, ord_v, kidx_v, inb_mask=None):
    lines.append(f"  %{pfx}_g0 = v_cmp_gt_u32 %{ord_v}, %th16_v")
    lines.append(f"  %{pfx}_g1 = v_cmp_lt_u32 %{ord_v}, %hi16_v")
    lines.append(f"  %{pfx}_gtm0 = s_and_b64 %{pfx}_g0, %{pfx}_g1")
    if inb_mask is not None:
        lines.append(f"  %{pfx}_gtm = s_and_b64 %{pfx}_gtm0, %{inb_mask}")
    else:
        lines.append(f"  %{pfx}_gtm = copy %{pfx}_gtm0 : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr x2>")
    lines.append(f"  %{pfx}_gtlo = slice %{pfx}_gtm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    lines.append(f"  %{pfx}_hasgt = s_cmp_gt_u32 %{pfx}_gtlo, %s_0")
    lines.append(f"  low.cond_br %{pfx}_hasgt, ^{pfx}_gt, ^{pfx}_ckeq : reg<amdgpu.scc>")
    lines.append(f"^{pfx}_gt:")
    lines.append(f"  %{pfx}_gcnt = s_bcnt1_i32_b32 %{pfx}_gtlo")
    lines.append(f"  %{pfx}_gcntv = v_mov_b32_copy %{pfx}_gcnt")
    lines.append(f"  %{pfx}_ginc = v_cndmask_b32 %zero_v, %{pfx}_gcntv, %is_l0")
    lines.append(f"  %{pfx}_gold = ds_add_rtn_u32 %ad_l0_gt, %{pfx}_ginc")
    lines.append(f"  %{pfx}_gbs = v_readfirstlane_b32 %{pfx}_gold")
    lines.append(f"  %{pfx}_gbv = v_mov_b32_copy %{pfx}_gbs")
    lines.append(f"  %{pfx}_gmv = v_mov_b32_copy %{pfx}_gtlo")
    lines.append(f"  %{pfx}_gpre = v_and_b32 %{pfx}_gmv, %lane_lo_mask")
    lines.append(f"  %{pfx}_grk = v_bcnt_u32_b32 %{pfx}_gpre, %zero_v")
    lines.append(f"  %{pfx}_gpos = v_add_u32 %{pfx}_gbv, %{pfx}_grk")
    lines.append(f"  %{pfx}_gpx4 = v_lshlrev_b32_src0_inline %{pfx}_gpos, 2")
    lines.append(f"  %{pfx}_gwad0 = v_add_u32 %lds_base, %{pfx}_gpx4")
    lines.append(f"  %{pfx}_gwad = v_cndmask_b32 %ad_dummy_sout, %{pfx}_gwad0, %{pfx}_gtm")
    lines.append(f"  ds_write_b32 %{pfx}_gwad, %{kidx_v}")
    lines.append(f"  low.br ^{pfx}_ckeq")
    lines.append(f"^{pfx}_ckeq:")
    lines.append(f"  %{pfx}_eqm0 = v_cmp_eq_i32 %{ord_v}, %th16_v")
    if inb_mask is not None:
        lines.append(f"  %{pfx}_eqm = s_and_b64 %{pfx}_eqm0, %{inb_mask}")
    else:
        lines.append(f"  %{pfx}_eqm = copy %{pfx}_eqm0 : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr x2>")
    lines.append(f"  %{pfx}_eqlo = slice %{pfx}_eqm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    lines.append(f"  %{pfx}_haseq = s_cmp_gt_u32 %{pfx}_eqlo, %s_0")
    lines.append(f"  low.cond_br %{pfx}_haseq, ^{pfx}_eq, ^{pfx}_dn : reg<amdgpu.scc>")
    lines.append(f"^{pfx}_eq:")
    lines.append(f"  %{pfx}_ecnt = s_bcnt1_i32_b32 %{pfx}_eqlo")
    lines.append(f"  %{pfx}_ecntv = v_mov_b32_copy %{pfx}_ecnt")
    lines.append(f"  %{pfx}_einc = v_cndmask_b32 %zero_v, %{pfx}_ecntv, %is_l0")
    lines.append(f"  %{pfx}_eold = ds_add_rtn_u32 %ad_l0_eq6, %{pfx}_einc")
    lines.append(f"  %{pfx}_ebs = v_readfirstlane_b32 %{pfx}_eold")
    lines.append(f"  %{pfx}_ebv = v_mov_b32_copy %{pfx}_ebs")
    lines.append(f"  %{pfx}_emv = v_mov_b32_copy %{pfx}_eqlo")
    lines.append(f"  %{pfx}_epre = v_and_b32 %{pfx}_emv, %lane_lo_mask")
    lines.append(f"  %{pfx}_erk = v_bcnt_u32_b32 %{pfx}_epre, %zero_v")
    lines.append(f"  %{pfx}_epos = v_add_u32 %{pfx}_ebv, %{pfx}_erk")
    lines.append(f"  %{pfx}_efit = v_cmp_lt_u32 %{pfx}_epos, %rem6_v")
    lines.append(f"  %{pfx}_een = s_and_b64 %{pfx}_eqm, %{pfx}_efit")
    lines.append(f"  %{pfx}_eslot = v_add_u32 %eq6_base_v, %{pfx}_epos")
    lines.append(f"  %{pfx}_eslx4 = v_lshlrev_b32_src0_inline %{pfx}_eslot, 2")
    lines.append(f"  %{pfx}_ewad0 = v_add_u32 %lds_base, %{pfx}_eslx4")
    lines.append(f"  %{pfx}_ewad = v_cndmask_b32 %ad_dummy_sout, %{pfx}_ewad0, %{pfx}_een")
    lines.append(f"  ds_write_b32 %{pfx}_ewad, %{kidx_v}")
    lines.append(f"  low.br ^{pfx}_dn")
    lines.append(f"^{pfx}_dn:")


def build_topk_kernel() -> str:
    L = []
    L.extend([
        "low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_dsa_idx_topk2048_u16_p35(",
        "    %tid: reg<amdgpu.vgpr>,",
        "    %tok: reg<amdgpu.sgpr>,",
        "    %scores_base: reg<amdgpu.sgpr x2>,",
        "    %pos_base: reg<amdgpu.sgpr x2>,",
        "    %out_idx_base: reg<amdgpu.sgpr x2>,",
        "    %out_len_base: reg<amdgpu.sgpr x2>,",
        "    %score_stride: reg<amdgpu.sgpr>,",
        "    %out_stride: reg<amdgpu.sgpr>,",
        "    %topk: reg<amdgpu.sgpr>,",
        "    %swa_win: reg<amdgpu.sgpr>) asm {",
        "  // 12,592 B LDS <= 13,107 B -> 5 WGs/WGP = 40 waves/WGP (IDENTICAL to P22!):",
        "  //   Phase A: [0..4095] hist0_c0[1024], [4096..8191] hist0_c1[1024], [8192..8223] wsum[8]",
        "  //   Phase B: [0..8191] sout[2048], [8192..12287] stash[1024], [12288..12543] hist6[64]",
        "  //   Scalars: 12544 m_th10, 12548 m_rem10, 12552 cnt_gt, 12556 cnt_eq, 12560 m_th6, 12564 m_rem6, 12568 cnt_eq6",
        "  //   Sinks:   12572 dummy_sc, 12576 dummy_at, 12580 dummy_sout",
        "  %lds = storage {byte_alignment = 16, byte_length = 12592} : low.storage<workgroup>",
        "  %lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>",
        "  %wv_v = v_lshrrev_b32_src0_inline %tid, 5",
        "  %wv_s = v_readfirstlane_b32 %wv_v",
        "  %lane = v_and_b32_src0_inline %tid, 31",
        "  %s_0 = s_mov_b32 0",
        "  %s_1 = s_mov_b32 1",
        "  %s_2 = s_mov_b32 2",
        "  %s_6 = s_mov_b32 6",
        "  %s_7 = s_mov_b32 7",
        "  %s_12 = s_mov_b32 12",
        "  %s_256 = s_mov_b32 256",
        "  %s_1024 = s_mov_b32 1024",
        "  %s_2048 = s_mov_b32 2048",
        "  %s_m1 = s_mov_b32 4294967295",
        "  %zero_v = v_mov_b32 0",
        "  %c_1 = v_mov_b32 1",
        "  %c_3 = v_mov_b32 3",
        "  %c_63 = v_mov_b32 63",
        "  %c_1023 = v_mov_b32 1023",
        "  %c_1024 = v_mov_b32 1024",
        "  %c_2047 = v_mov_b32 2047",
        "  %c_ffff = v_mov_b32 65535",
        "  %c_all1 = v_mov_b32 4294967295",
        "  %lane_bit = v_lshlrev_b32 %lane, %c_1",
        "  %lane_lo_mask = v_sub_nc_u32 %lane_bit, %c_1",
        "  %is_l0 = v_cmp_eq_i32 %lane, %zero_v",
        "",
        "  %t_x4 = s_lshl_b32 %tok, %s_2",
        "  %t_x4_v = v_mov_b32_copy %t_x4",
        "  %pos_v = global_load_b32_saddr %t_x4_v, %pos_base",
        "  %pos_s = v_readfirstlane_b32 %pos_v",
        "  %seq_len = s_add_u32 %pos_s, %s_1",
        "  %swa_len = s_min_u32 %seq_len, %swa_win",
        "  %has_hist = s_cmp_gt_u32 %seq_len, %swa_win",
        "  %hl_raw = s_sub_u32 %seq_len, %swa_win",
        "  %hist_len = s_cselect_b32 %hl_raw, %s_0, %has_hist",
        "  %idx_len = s_min_u32 %hist_len, %topk",
        "  %tot_len = s_add_u32 %idx_len, %swa_len",
        "  %swa_start = s_sub_u32 %seq_len, %swa_len",
        "  %is_w0_l = s_cmp_eq_i32 %wv_s, %s_0",
        "  low.cond_br %is_w0_l, ^st_len, ^chk_fast : reg<amdgpu.scc>",
        "^st_len:",
        "  %tot_len_v = v_mov_b32_copy %tot_len",
        "  global_store_b32_saddr %t_x4_v, %tot_len_v, %out_len_base",
        "  low.br ^chk_fast",
        "^chk_fast:",
        "  %out_row_b = s_lshl_b32 %out_stride, %s_2",
        "  %out_t_s = s_mul_i32 %tok, %out_row_b",
        "  %out_t_v = v_mov_b32_copy %out_t_s",
        "  %fast_ok = s_cmp_le_u32 %hist_len, %topk",
        "  low.cond_br %fast_ok, ^fast_path, ^radix_path : reg<amdgpu.scc>",
        "^fast_path:",
        "  %tot_v_f = v_mov_b32_copy %tot_len",
        "  low.br ^floop(%s_0: reg<amdgpu.sgpr>)",
        "^floop(%fc: reg<amdgpu.sgpr>):",
        "  %fmore = s_cmp_lt_u32 %fc, %out_stride",
        "  low.cond_br %fmore, ^fbody, ^ret : reg<amdgpu.scc>",
        "^fbody:",
        "  %fc_p256 = s_add_u32 %fc, %s_256",
        "  %f_full = s_cmp_le_u32 %fc_p256, %out_stride",
        "  low.cond_br %f_full, ^ffull, ^ftail : reg<amdgpu.scc>",
        "^ffull:",
        "  %fc_v = v_mov_b32_copy %fc",
        "  %col_f = v_add_u32 %fc_v, %tid",
        "  %vld_f = v_cmp_lt_u32 %col_f, %tot_v_f",
        "  %val_f = v_cndmask_b32 %c_all1, %col_f, %vld_f",
        "  %cx4_f = v_lshlrev_b32_src0_inline %col_f, 2",
        "  %oad_f = v_add_u32 %out_t_v, %cx4_f",
        "  global_store_b32_saddr %oad_f, %val_f, %out_idx_base",
        "  %fcn = s_add_u32 %fc, %s_256",
        "  low.br ^floop(%fcn: reg<amdgpu.sgpr>)",
        "^ftail:",
        "  %is_w0_ft = s_cmp_eq_i32 %wv_s, %s_0",
        "  low.cond_br %is_w0_ft, ^ft_go, ^ret : reg<amdgpu.scc>",
        "^ft_go:",
        "  low.br ^ft_loop(%fc: reg<amdgpu.sgpr>)",
        "^ft_loop(%fi: reg<amdgpu.sgpr>):",
        "  %ftm = s_cmp_lt_u32 %fi, %out_stride",
        "  low.cond_br %ftm, ^ft_b, ^ret : reg<amdgpu.scc>",
        "^ft_b:",
        "  %ft_ok = s_cmp_lt_u32 %fi, %tot_len",
        "  %ft_val = s_cselect_b32 %fi, %s_m1, %ft_ok",
        "  %ft_x4 = s_lshl_b32 %fi, %s_2",
        "  %ft_ad_s = s_add_u32 %out_t_s, %ft_x4",
        "  %ft_ad_v = v_mov_b32_copy %ft_ad_s",
        "  %ft_val_v = v_mov_b32_copy %ft_val",
        "  global_store_b32_saddr %ft_ad_v, %ft_val_v, %out_idx_base",
        "  %fin = s_add_u32 %fi, %s_1",
        "  low.br ^ft_loop(%fin: reg<amdgpu.sgpr>)",
        "",
        "^radix_path:",
        "  %sc_row_b = s_lshl_b32 %score_stride, %s_1",
        "  %sc_t_s = s_mul_i32 %tok, %sc_row_b",
        "  %sc_t_v = v_mov_b32_copy %sc_t_s",
        "  %hl_v = v_mov_b32_copy %hist_len",
        "  %hl_m1_s = s_sub_u32 %hist_len, %s_1",
        "  %hl_m1_v = v_mov_b32_copy %hl_m1_s",
        "  %s_n2047 = s_mov_b32 4294965248",
        "  %hl_full_raw = s_and_b32 %hist_len, %s_n2047",
        "  %st_m7 = s_and_b32 %score_stride, %s_7",
        "  %st_al16 = s_cmp_eq_i32 %st_m7, %s_0",
        "  %hl_full = s_cselect_b32 %hl_full_raw, %s_0, %st_al16",
        "",
        "  %tid_x4 = v_lshlrev_b32_src0_inline %tid, 2",
        "  %tid_x8 = v_lshlrev_b32_src0_inline %tid, 3",
        "  %tid_x16 = v_lshlrev_b32_src0_inline %tid, 4",
        "  %hist_tid16_ad = v_add_u32 %lds_base, %tid_x16",
        "  %hcopy_s = s_and_b32 %wv_s, %s_1",
        "  %hcopy_b = s_lshl_b32 %hcopy_s, %s_12",
        "  %hcopy_v = v_mov_b32_copy %hcopy_b",
        "  %hist_my_base = v_add_u32 %lds_base, %hcopy_v",
        "",
        "  %wv_x4_s = s_lshl_b32 %wv_s, %s_2",
        "  %wv_x4_v = v_mov_b32_copy %wv_x4_s",
        "  %wsum_wr_ad = v_add_u32 %lds_base, %wv_x4_v",
        "  %c_o_stash = v_mov_b32 8192",
        "  %c_o_h6 = v_mov_b32 12288",
        "  %c_o_th10 = v_mov_b32 12544",
        "  %c_o_rem10 = v_mov_b32 12548",
        "  %c_o_gt = v_mov_b32 12552",
        "  %c_o_eq = v_mov_b32 12556",
        "  %c_o_th6 = v_mov_b32 12560",
        "  %c_o_rem6 = v_mov_b32 12564",
        "  %c_o_eq6 = v_mov_b32 12568",
        "  %c_o_dsc = v_mov_b32 12572",
        "  %c_o_dat = v_mov_b32 12576",
        "  %c_o_dso = v_mov_b32 12580",
        "  %ad_stash = v_add_u32 %lds_base, %c_o_stash",
        "  %ad_hist6 = v_add_u32 %lds_base, %c_o_h6",
        "  %ad_th10 = v_add_u32 %lds_base, %c_o_th10",
        "  %ad_rem10 = v_add_u32 %lds_base, %c_o_rem10",
        "  %ad_cnt_gt = v_add_u32 %lds_base, %c_o_gt",
        "  %ad_cnt_eq = v_add_u32 %lds_base, %c_o_eq",
        "  %ad_th6 = v_add_u32 %lds_base, %c_o_th6",
        "  %ad_rem6 = v_add_u32 %lds_base, %c_o_rem6",
        "  %ad_cnt_eq6 = v_add_u32 %lds_base, %c_o_eq6",
        "  %ad_dummy_sc = v_add_u32 %lds_base, %c_o_dsc",
        "  %ad_dummy_at = v_add_u32 %lds_base, %c_o_dat",
        "  %ad_dummy_sout = v_add_u32 %lds_base, %c_o_dso",
        "  %ad_l0_gt = v_cndmask_b32 %ad_dummy_at, %ad_cnt_gt, %is_l0",
        "  %ad_l0_eq = v_cndmask_b32 %ad_dummy_at, %ad_cnt_eq, %is_l0",
        "  %ad_l0_eq6 = v_cndmask_b32 %ad_dummy_at, %ad_cnt_eq6, %is_l0",
        "",
        "  // Zero hist0[2][1024] (8 KiB) in 2 ds_write_b128 + hist6[64] + counters ONCE",
        "  %z4 = concat(%zero_v, %zero_v, %zero_v, %zero_v) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>",
        "  ds_write_b128 %hist_tid16_ad, %z4 {offset = 0}",
        "  ds_write_b128 %hist_tid16_ad, %z4 {offset = 4096}",
        "  %t64_z = v_and_b32 %tid, %c_63",
        "  %t64_x4 = v_lshlrev_b32_src0_inline %t64_z, 2",
        "  %h6_zad = v_add_u32 %ad_hist6, %t64_x4",
        "  ds_write_b32 %h6_zad, %zero_v",
        "  %is_w0_z = s_cmp_eq_i32 %wv_s, %s_0",
        "  low.cond_br %is_w0_z, ^z_cnt, ^z_dn : reg<amdgpu.scc>",
        "^z_cnt:",
        "  ds_write_b32 %ad_cnt_gt, %zero_v",
        "  ds_write_b32 %ad_cnt_eq, %zero_v",
        "  ds_write_b32 %ad_cnt_eq6, %zero_v",
        "  low.br ^z_dn",
        "^z_dn:",
        "  s_barrier",
        "",
        "  // === PASS 0: 10-bit FP16 MSB histogram (2-way replicated, 2048 keys/iter via b128) ===",
        "  low.br ^p0_f(%s_0: reg<amdgpu.sgpr>)",
        "^p0_f(%p0_j0: reg<amdgpu.sgpr>):",
        "  %p0_fm = s_cmp_lt_u32 %p0_j0, %hl_full",
        "  low.cond_br %p0_fm, ^p0_fb, ^p0_tl_init : reg<amdgpu.scc>",
        "^p0_fb:",
        "  %p0_j0x2 = s_lshl_b32 %p0_j0, %s_1",
        "  %p0_j0x2v = v_mov_b32_copy %p0_j0x2",
        "  %p0_b0 = v_add_u32 %sc_t_v, %p0_j0x2v",
        "  %p0_sad = v_add_u32 %p0_b0, %tid_x16",
        "  %p0_v4 = global_load_b128_saddr %p0_sad, %scores_base",
    ])
    for c in range(4):
        L.extend([
            f"  %p0_w{c} = slice %p0_v4[{c}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>",
            f"  %p0_kl{c} = v_bfe_u32_offset_width_inline %p0_w{c} {{offset = 6, width = 10}}",
            f"  %p0_kl{c}x = v_lshlrev_b32_src0_inline %p0_kl{c}, 2",
            f"  %p0_al{c} = v_add_u32 %hist_my_base, %p0_kl{c}x",
            f"  ds_add_u32 %p0_al{c}, %c_1",
            f"  %p0_kh{c} = v_lshrrev_b32_src0_inline %p0_w{c}, 22",
            f"  %p0_kh{c}x = v_lshlrev_b32_src0_inline %p0_kh{c}, 2",
            f"  %p0_ah{c} = v_add_u32 %hist_my_base, %p0_kh{c}x",
            f"  ds_add_u32 %p0_ah{c}, %c_1",
        ])
    L.extend([
        "  %p0_jn = s_add_u32 %p0_j0, %s_2048",
        "  low.br ^p0_f(%p0_jn: reg<amdgpu.sgpr>)",
        "^p0_tl_init:",
        "  low.br ^p0_tl(%hl_full: reg<amdgpu.sgpr>)",
        "^p0_tl(%p0_tj0: reg<amdgpu.sgpr>):",
        "  %p0_tm = s_cmp_lt_u32 %p0_tj0, %hist_len",
        "  low.cond_br %p0_tm, ^p0_tb, ^p0_hd : reg<amdgpu.scc>",
        "^p0_tb:",
        "  %p0_tj0v = v_mov_b32_copy %p0_tj0",
        "  %p0_tj = v_add_u32 %p0_tj0v, %tid",
        "  %p0_tinb = v_cmp_lt_u32 %p0_tj, %hl_v",
        "  %p0_tjcl = v_min_u32 %p0_tj, %hl_m1_v",
        "  %p0_tjx2 = v_lshlrev_b32_src0_inline %p0_tjcl, 1",
        "  %p0_tad = v_add_u32 %sc_t_v, %p0_tjx2",
        "  %p0_tu = global_load_u16_saddr %p0_tad, %scores_base",
        "  %p0_tk = v_lshrrev_b32_src0_inline %p0_tu, 6",
        "  %p0_tkx = v_lshlrev_b32_src0_inline %p0_tk, 2",
        "  %p0_tba = v_add_u32 %hist_my_base, %p0_tkx",
        "  %p0_tinc = v_cndmask_b32 %zero_v, %c_1, %p0_tinb",
        "  ds_add_u32 %p0_tba, %p0_tinc",
        "  %p0_tjn = s_add_u32 %p0_tj0, %s_256",
        "  low.br ^p0_tl(%p0_tjn: reg<amdgpu.sgpr>)",
        "",
        "^p0_hd:",
        "  s_barrier",
        "  // 1-barrier descending scan of 1024 bins (4 bins/thread, fusing 2 copies via 2 ds_read_b128)",
        "  %hi_bin = v_sub_nc_u32 %c_1023, %tid_x4",
        "  %b_lo = v_sub_nc_u32 %hi_bin, %c_3",
        "  %b_lo_x4 = v_lshlrev_b32_src0_inline %b_lo, 2",
        "  %h_rad = v_add_u32 %lds_base, %b_lo_x4",
        "  %hc0 = ds_read_b128 %h_rad {offset = 0}",
        "  %hc1 = ds_read_b128 %h_rad {offset = 4096}",
    ])
    for k in range(4):
        sl = 3 - k
        L.extend([
            f"  %h0_{k} = slice %hc0[{sl}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>",
            f"  %h1_{k} = slice %hc1[{sl}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>",
            f"  %hv_{k} = v_add_u32 %h0_{k}, %h1_{k}",
        ])
        if k == 0:
            L.append("  %hs_0 = v_add_u32 %zero_v, %hv_0")
        else:
            L.append(f"  %hs_{k} = v_add_u32 %hs_{k-1}, %hv_{k}")
    prev = "hs_3"
    for st in (1, 2, 4, 8, 16):
        L.extend([
            f"  %sc0_cs{st} = v_mov_b32 {st}",
            f"  %sc0_ge{st} = v_cmp_ge_u32 %lane, %sc0_cs{st}",
            f"  %sc0_sl{st} = v_sub_nc_u32 %lane, %sc0_cs{st}",
            f"  %sc0_sr{st} = v_cndmask_b32 %zero_v, %sc0_sl{st}, %sc0_ge{st}",
            f"  %sc0_sa{st} = v_lshlrev_b32_src0_inline %sc0_sr{st}, 2",
            f"  %sc0_nb{st} = ds_bpermute_b32 %sc0_sa{st}, %{prev}",
            f"  %sc0_ad{st} = v_cndmask_b32 %zero_v, %sc0_nb{st}, %sc0_ge{st}",
            f"  %sc0_nx{st} = v_add_u32 %{prev}, %sc0_ad{st}",
        ])
        prev = f"sc0_nx{st}"
    L.extend([
        "  %sc0_c124 = v_mov_b32 124",
        "  %sc0_wtot = ds_bpermute_b32 %sc0_c124, %sc0_nx16",
        "  ds_write_b32 %wsum_wr_ad, %sc0_wtot {offset = 8192}",
        "  s_barrier",
    ])
    wprev = "zero_v"
    for wj in range(8):
        L.extend([
            f"  %sc0_ws{wj} = ds_read_b32 %lds_base {{offset = {8192 + wj*4}}}",
            f"  %sc0_cj{wj} = v_mov_b32 {wj}",
            f"  %sc0_lt{wj} = v_cmp_lt_u32 %sc0_cj{wj}, %wv_v",
            f"  %sc0_wa{wj} = v_cndmask_b32 %zero_v, %sc0_ws{wj}, %sc0_lt{wj}",
            f"  %sc0_wo{wj} = v_add_u32 %{wprev}, %sc0_wa{wj}",
        ])
        wprev = f"sc0_wo{wj}"
    L.extend([
        "  %sc0_ex_w = v_sub_nc_u32 %sc0_nx16, %hs_3",
        "  %sc0_te = v_add_u32 %sc0_wo7, %sc0_ex_w",
        "  %sc0_ti = v_add_u32 %sc0_wo7, %sc0_nx16",
        "  %tk_v0 = v_mov_b32_copy %topk",
        "  %sc0_ok1 = v_cmp_lt_u32 %sc0_te, %tk_v0",
        "  %sc0_ok2 = v_cmp_ge_u32 %sc0_ti, %tk_v0",
        "  %sc0_win = s_and_b64 %sc0_ok1, %sc0_ok2",
        "  %sc0_wlo = slice %sc0_win[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
        "  %sc0_hasw = s_cmp_gt_u32 %sc0_wlo, %s_0",
        "  low.cond_br %sc0_hasw, ^sc0_wr, ^sc0_dn : reg<amdgpu.scc>",
        "^sc0_wr:",
        "  %sc0_rem_g = v_sub_nc_u32 %tk_v0, %sc0_te",
    ])
    hs_prev = ["zero_v", "hs_0", "hs_1", "hs_2"]
    hs_cur = ["hs_0", "hs_1", "hs_2", "hs_3"]
    fb_p, fr_p = "zero_v", "zero_v"
    for k in range(4):
        L.extend([
            f"  %s0k_lt_{k} = v_cmp_lt_u32 %{hs_prev[k]}, %sc0_rem_g",
            f"  %s0k_ge_{k} = v_cmp_ge_u32 %{hs_cur[k]}, %sc0_rem_g",
            f"  %s0k_m_{k} = s_and_b64 %s0k_lt_{k}, %s0k_ge_{k}",
            f"  %s0k_ck_{k} = v_mov_b32 {k}",
            f"  %s0k_bn_{k} = v_sub_nc_u32 %hi_bin, %s0k_ck_{k}",
            f"  %s0k_rm_{k} = v_sub_nc_u32 %sc0_rem_g, %{hs_prev[k]}",
            f"  %s0_fb_{k} = v_cndmask_b32 %{fb_p}, %s0k_bn_{k}, %s0k_m_{k}",
            f"  %s0_fr_{k} = v_cndmask_b32 %{fr_p}, %s0k_rm_{k}, %s0k_m_{k}",
        ])
        fb_p, fr_p = f"s0_fb_{k}", f"s0_fr_{k}"
    L.extend([
        "  %sc0_ad_b = v_cndmask_b32 %ad_dummy_sc, %ad_th10, %sc0_win",
        "  %sc0_ad_r = v_cndmask_b32 %ad_dummy_sc, %ad_rem10, %sc0_win",
        "  ds_write_b32 %sc0_ad_b, %s0_fb_3",
        "  ds_write_b32 %sc0_ad_r, %s0_fr_3",
        "  low.br ^sc0_dn",
        "^sc0_dn:",
        "  s_barrier",
        "  %th10_r = ds_read_b32 %ad_th10",
        "  %rem10_r = ds_read_b32 %ad_rem10",
        "  %th10_s = v_readfirstlane_b32 %th10_r",
        "  %rem10_s = v_readfirstlane_b32 %rem10_r",
        "  %th10_v = v_mov_b32_copy %th10_s",
        "  %rem10_v = v_mov_b32_copy %rem10_s",
        "",
        "  // === PASS 1 (BATCHED 1-ATOMIC-PER-8-KEYS!): Emit k10 > th10 -> sout, Stash k10 == th10 -> stash[1024] + hist6 ===",
        "  low.br ^p1_f(%s_0: reg<amdgpu.sgpr>)",
        "^p1_f(%p1_j0: reg<amdgpu.sgpr>):",
        "  %p1_fm = s_cmp_lt_u32 %p1_j0, %hl_full",
        "  low.cond_br %p1_fm, ^p1_fb, ^p1_tl_init : reg<amdgpu.scc>",
        "^p1_fb:",
        "  %p1_j0x2 = s_lshl_b32 %p1_j0, %s_1",
        "  %p1_j0x2v = v_mov_b32_copy %p1_j0x2",
        "  %p1_b0 = v_add_u32 %sc_t_v, %p1_j0x2v",
        "  %p1_sad = v_add_u32 %p1_b0, %tid_x16",
        "  %p1_v4 = global_load_b128_saddr %p1_sad, %scores_base",
        "  %p1_j0v = v_mov_b32_copy %p1_j0",
        "  %p1_jbase = v_add_u32 %p1_j0v, %tid_x8",
    ])
    # Step A: Compare all 8 elements -> 8 gtlo SGPRs + 8 eqlo SGPRs (0 VGPR live bloat!)
    for c in range(4):
        L.append(f"  %p1_w{c} = slice %p1_v4[{c}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        ei, oi = 2 * c, 2 * c + 1
        L.extend([
            f"  %p1_kl_{ei} = v_bfe_u32_offset_width_inline %p1_w{c} {{offset = 6, width = 10}}",
            f"  %p1_gm_{ei} = v_cmp_gt_u32 %p1_kl_{ei}, %th10_v",
            f"  %p1_gl_{ei} = slice %p1_gm_{ei}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
            f"  %p1_em_{ei} = v_cmp_eq_i32 %p1_kl_{ei}, %th10_v",
            f"  %p1_el_{ei} = slice %p1_em_{ei}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
            f"  %p1_kh_{oi} = v_lshrrev_b32_src0_inline %p1_w{c}, 22",
            f"  %p1_gm_{oi} = v_cmp_gt_u32 %p1_kh_{oi}, %th10_v",
            f"  %p1_gl_{oi} = slice %p1_gm_{oi}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
            f"  %p1_em_{oi} = v_cmp_eq_i32 %p1_kh_{oi}, %th10_v",
            f"  %p1_el_{oi} = slice %p1_em_{oi}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
        ])
    # OR-reduce gtlo and eqlo in SGPRs
    L.extend([
        "  %p1_go01 = s_or_b32 %p1_gl_0, %p1_gl_1",
        "  %p1_go23 = s_or_b32 %p1_gl_2, %p1_gl_3",
        "  %p1_go45 = s_or_b32 %p1_gl_4, %p1_gl_5",
        "  %p1_go67 = s_or_b32 %p1_gl_6, %p1_gl_7",
        "  %p1_go03 = s_or_b32 %p1_go01, %p1_go23",
        "  %p1_go47 = s_or_b32 %p1_go45, %p1_go67",
        "  %p1_gany = s_or_b32 %p1_go03, %p1_go47",
        "  %p1_hasgt = s_cmp_gt_u32 %p1_gany, %s_0",
        "  low.cond_br %p1_hasgt, ^p1_bgt, ^p1_ck_beq : reg<amdgpu.scc>",
        "^p1_bgt:",
    ])
    # Step B: Batched GT emit — ONE ds_add_rtn_u32 for ALL 8 elements!
    for i in range(8):
        L.append(f"  %p1_gc_{i} = s_bcnt1_i32_b32 %p1_gl_{i}")
    L.append("  %p1_gs_1 = s_add_u32 %p1_gc_0, %p1_gc_1")
    for i in range(2, 8):
        L.append(f"  %p1_gs_{i} = s_add_u32 %p1_gs_{i-1}, %p1_gc_{i}")
    L.extend([
        "  %p1_gtotv = v_mov_b32_copy %p1_gs_7",
        "  %p1_ginc = v_cndmask_b32 %zero_v, %p1_gtotv, %is_l0",
        "  %p1_gold = ds_add_rtn_u32 %ad_l0_gt, %p1_ginc",
        "  %p1_gbs = v_readfirstlane_b32 %p1_gold",
    ])
    # Emit each non-zero element i=0..7 using its pre-reserved offset
    for i in range(8):
        L.extend([
            f"  %p1_gh_{i} = s_cmp_gt_u32 %p1_gl_{i}, %s_0",
            f"  low.cond_br %p1_gh_{i}, ^p1_gw_{i}, ^p1_gd_{i} : reg<amdgpu.scc>",
            f"^p1_gw_{i}:",
        ])
        if i == 0:
            bs = "p1_gbs"
        elif i == 1:
            L.append("  %p1_gb_1 = s_add_u32 %p1_gbs, %p1_gc_0")
            bs = "p1_gb_1"
        else:
            L.append(f"  %p1_gb_{i} = s_add_u32 %p1_gbs, %p1_gs_{i-1}")
            bs = f"p1_gb_{i}"
        L.extend([
            f"  %p1_gbv_{i} = v_mov_b32_copy %{bs}",
            f"  %p1_gmv_{i} = v_mov_b32_copy %p1_gl_{i}",
            f"  %p1_gpr_{i} = v_and_b32 %p1_gmv_{i}, %lane_lo_mask",
            f"  %p1_grk_{i} = v_bcnt_u32_b32 %p1_gpr_{i}, %zero_v",
            f"  %p1_gpo_{i} = v_add_u32 %p1_gbv_{i}, %p1_grk_{i}",
            f"  %p1_gpx_{i} = v_lshlrev_b32_src0_inline %p1_gpo_{i}, 2",
            f"  %p1_gw0_{i} = v_add_u32 %lds_base, %p1_gpx_{i}",
            f"  %p1_gmk_{i} = concat(%p1_gl_{i}, %s_0) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>",
            f"  %p1_gwa_{i} = v_cndmask_b32 %ad_dummy_sout, %p1_gw0_{i}, %p1_gmk_{i}",
        ])
        if i == 0:
            L.append(f"  ds_write_b32 %p1_gwa_{i}, %p1_jbase")
        else:
            L.append(f"  %p1_gci_{i} = v_mov_b32 {i}")
            L.append(f"  %p1_gki_{i} = v_add_u32 %p1_jbase, %p1_gci_{i}")
            L.append(f"  ds_write_b32 %p1_gwa_{i}, %p1_gki_{i}")
        L.append(f"  low.br ^p1_gd_{i}")
        L.append(f"^p1_gd_{i}:")
    L.extend([
        "  low.br ^p1_ck_beq",
        "^p1_ck_beq:",
        "  %p1_eo01 = s_or_b32 %p1_el_0, %p1_el_1",
        "  %p1_eo23 = s_or_b32 %p1_el_2, %p1_el_3",
        "  %p1_eo45 = s_or_b32 %p1_el_4, %p1_el_5",
        "  %p1_eo67 = s_or_b32 %p1_el_6, %p1_el_7",
        "  %p1_eo03 = s_or_b32 %p1_eo01, %p1_eo23",
        "  %p1_eo47 = s_or_b32 %p1_eo45, %p1_eo67",
        "  %p1_eany = s_or_b32 %p1_eo03, %p1_eo47",
        "  %p1_haseq = s_cmp_gt_u32 %p1_eany, %s_0",
        "  low.cond_br %p1_haseq, ^p1_beq, ^p1_bdn : reg<amdgpu.scc>",
        "^p1_beq:",
    ])
    # Step C: Batched EQ stash + hist6 — ONE ds_add_rtn_u32 for ALL 8 elements!
    for i in range(8):
        L.append(f"  %p1_ec_{i} = s_bcnt1_i32_b32 %p1_el_{i}")
    L.append("  %p1_es_1 = s_add_u32 %p1_ec_0, %p1_ec_1")
    for i in range(2, 8):
        L.append(f"  %p1_es_{i} = s_add_u32 %p1_es_{i-1}, %p1_ec_{i}")
    L.extend([
        "  %p1_etotv = v_mov_b32_copy %p1_es_7",
        "  %p1_einc = v_cndmask_b32 %zero_v, %p1_etotv, %is_l0",
        "  %p1_eold = ds_add_rtn_u32 %ad_l0_eq, %p1_einc",
        "  %p1_ebs = v_readfirstlane_b32 %p1_eold",
    ])
    for i in range(8):
        c = i // 2
        is_hi = (i & 1) == 1
        L.extend([
            f"  %p1_eh_{i} = s_cmp_gt_u32 %p1_el_{i}, %s_0",
            f"  low.cond_br %p1_eh_{i}, ^p1_ew_{i}, ^p1_ed_{i} : reg<amdgpu.scc>",
            f"^p1_ew_{i}:",
        ])
        if i == 0:
            bs = "p1_ebs"
        elif i == 1:
            L.append("  %p1_eb_1 = s_add_u32 %p1_ebs, %p1_ec_0")
            bs = "p1_eb_1"
        else:
            L.append(f"  %p1_eb_{i} = s_add_u32 %p1_ebs, %p1_es_{i-1}")
            bs = f"p1_eb_{i}"
        if is_hi:
            L.append(f"  %p1_lb_{i} = v_bfe_u32_offset_width_inline %p1_w{c} {{offset = 16, width = 6}}")
        else:
            L.append(f"  %p1_lb_{i} = v_and_b32 %p1_w{c}, %c_63")
        L.extend([
            f"  %p1_emk_{i} = concat(%p1_el_{i}, %s_0) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>",
            f"  %p1_h6x_{i} = v_lshlrev_b32_src0_inline %p1_lb_{i}, 2",
            f"  %p1_h6a_{i} = v_add_u32 %ad_hist6, %p1_h6x_{i}",
            f"  %p1_h6i_{i} = v_cndmask_b32 %zero_v, %c_1, %p1_emk_{i}",
            f"  ds_add_u32 %p1_h6a_{i}, %p1_h6i_{i}",
            f"  %p1_ebv_{i} = v_mov_b32_copy %{bs}",
            f"  %p1_emv_{i} = v_mov_b32_copy %p1_el_{i}",
            f"  %p1_epr_{i} = v_and_b32 %p1_emv_{i}, %lane_lo_mask",
            f"  %p1_erk_{i} = v_bcnt_u32_b32 %p1_epr_{i}, %zero_v",
            f"  %p1_epo_{i} = v_add_u32 %p1_ebv_{i}, %p1_erk_{i}",
            f"  %p1_efi_{i} = v_cmp_lt_u32 %p1_epo_{i}, %c_1024",
            f"  %p1_een_{i} = s_and_b64 %p1_emk_{i}, %p1_efi_{i}",
            f"  %p1_s24_{i} = v_lshlrev_b32_src0_inline %p1_lb_{i}, 24",
        ])
        if i == 0:
            L.append(f"  %p1_epk_{i} = v_or_b32 %p1_s24_{i}, %p1_jbase")
        else:
            L.append(f"  %p1_eci_{i} = v_mov_b32 {i}")
            L.append(f"  %p1_eki_{i} = v_add_u32 %p1_jbase, %p1_eci_{i}")
            L.append(f"  %p1_epk_{i} = v_or_b32 %p1_s24_{i}, %p1_eki_{i}")
        L.extend([
            f"  %p1_spx_{i} = v_lshlrev_b32_src0_inline %p1_epo_{i}, 2",
            f"  %p1_sw0_{i} = v_add_u32 %ad_stash, %p1_spx_{i}",
            f"  %p1_swa_{i} = v_cndmask_b32 %ad_dummy_sout, %p1_sw0_{i}, %p1_een_{i}",
            f"  ds_write_b32 %p1_swa_{i}, %p1_epk_{i}",
            f"  low.br ^p1_ed_{i}",
            f"^p1_ed_{i}:",
        ])
    L.extend([
        "  low.br ^p1_bdn",
        "^p1_bdn:",
        "  %p1_jn = s_add_u32 %p1_j0, %s_2048",
        "  low.br ^p1_f(%p1_jn: reg<amdgpu.sgpr>)",
        "^p1_tl_init:",
        "  low.br ^p1_tl(%hl_full: reg<amdgpu.sgpr>)",
        "^p1_tl(%p1_tj0: reg<amdgpu.sgpr>):",
        "  %p1_tm = s_cmp_lt_u32 %p1_tj0, %hist_len",
        "  low.cond_br %p1_tm, ^p1_tb, ^p1_hd : reg<amdgpu.scc>",
        "^p1_tb:",
        "  %p1_tj0v = v_mov_b32_copy %p1_tj0",
        "  %p1_tj = v_add_u32 %p1_tj0v, %tid",
        "  %p1_tinb = v_cmp_lt_u32 %p1_tj, %hl_v",
        "  %p1_tjcl = v_min_u32 %p1_tj, %hl_m1_v",
        "  %p1_tjx2 = v_lshlrev_b32_src0_inline %p1_tjcl, 1",
        "  %p1_tad = v_add_u32 %sc_t_v, %p1_tjx2",
        "  %p1_tu = global_load_u16_saddr %p1_tad, %scores_base",
        "  %p1_tk = v_lshrrev_b32_src0_inline %p1_tu, 6",
    ])
    emit_p1_single(L, "p1t", "p1_tu", "p1_tk", "p1_tj", "p1_tinb")
    L.extend([
        "  %p1_tjn = s_add_u32 %p1_tj0, %s_256",
        "  low.br ^p1_tl(%p1_tjn: reg<amdgpu.sgpr>)",
        "",
        "^p1_hd:",
        "  s_barrier",
        "  // === PHASE C: Wave-0 64-bin descending scan of hist6[0..63] ===",
        "  %is_w0_s6 = s_cmp_eq_i32 %wv_s, %s_0",
        "  low.cond_br %is_w0_s6, ^s6_w0, ^s6_wait : reg<amdgpu.scc>",
        "^s6_w0:",
        "  %l_x2 = v_lshlrev_b32_src0_inline %lane, 1",
        "  %b6_hi = v_sub_nc_u32 %c_63, %l_x2",
        "  %b6_lo = v_sub_nc_u32 %b6_hi, %c_1",
        "  %b6_lox4 = v_lshlrev_b32_src0_inline %b6_lo, 2",
        "  %h6_rad = v_add_u32 %ad_hist6, %b6_lox4",
        "  %h6_v0 = ds_read_b32 %h6_rad {offset = 4}",
        "  %h6_v1 = ds_read_b32 %h6_rad {offset = 0}",
        "  %h6_ps = v_add_u32 %h6_v0, %h6_v1",
    ])
    prev6 = "h6_ps"
    for st in (1, 2, 4, 8, 16):
        L.extend([
            f"  %s6_cs{st} = v_mov_b32 {st}",
            f"  %s6_ge{st} = v_cmp_ge_u32 %lane, %s6_cs{st}",
            f"  %s6_sl{st} = v_sub_nc_u32 %lane, %s6_cs{st}",
            f"  %s6_sr{st} = v_cndmask_b32 %zero_v, %s6_sl{st}, %s6_ge{st}",
            f"  %s6_sa{st} = v_lshlrev_b32_src0_inline %s6_sr{st}, 2",
            f"  %s6_nb{st} = ds_bpermute_b32 %s6_sa{st}, %{prev6}",
            f"  %s6_ad{st} = v_cndmask_b32 %zero_v, %s6_nb{st}, %s6_ge{st}",
            f"  %s6_nx{st} = v_add_u32 %{prev6}, %s6_ad{st}",
        ])
        prev6 = f"s6_nx{st}"
    L.extend([
        "  %s6_ex = v_sub_nc_u32 %s6_nx16, %h6_ps",
        "  %s6_ok1 = v_cmp_lt_u32 %s6_ex, %rem10_v",
        "  %s6_ok2 = v_cmp_ge_u32 %s6_nx16, %rem10_v",
        "  %s6_win = s_and_b64 %s6_ok1, %s6_ok2",
        "  %s6_rem_l = v_sub_nc_u32 %rem10_v, %s6_ex",
        "  %s6_in0 = v_cmp_ge_u32 %h6_v0, %s6_rem_l",
        "  %s6_rem_1 = v_sub_nc_u32 %s6_rem_l, %h6_v0",
        "  %s6_fb = v_cndmask_b32 %b6_lo, %b6_hi, %s6_in0",
        "  %s6_fr = v_cndmask_b32 %s6_rem_1, %s6_rem_l, %s6_in0",
        "  %s6_ad_b = v_cndmask_b32 %ad_dummy_sc, %ad_th6, %s6_win",
        "  %s6_ad_r = v_cndmask_b32 %ad_dummy_sc, %ad_rem6, %s6_win",
        "  ds_write_b32 %s6_ad_b, %s6_fb",
        "  ds_write_b32 %s6_ad_r, %s6_fr",
        "  low.br ^s6_wait",
        "^s6_wait:",
        "  s_barrier",
        "  %th6_r = ds_read_b32 %ad_th6",
        "  %rem6_r = ds_read_b32 %ad_rem6",
        "  %ceq_r = ds_read_b32 %ad_cnt_eq",
        "  %th6_s = v_readfirstlane_b32 %th6_r",
        "  %rem6_s = v_readfirstlane_b32 %rem6_r",
        "  %cnt_eq_s = v_readfirstlane_b32 %ceq_r",
        "  %th6_v = v_mov_b32_copy %th6_s",
        "  %rem6_v = v_mov_b32_copy %rem6_s",
        "  %eq6_base_s = s_sub_u32 %topk, %rem6_s",
        "  %eq6_base_v = v_mov_b32_copy %eq6_base_s",
        "  %stash_ok = s_cmp_le_u32 %cnt_eq_s, %s_1024",
        "  low.cond_br %stash_ok, ^fin_stash_init, ^fin_fb_init : reg<amdgpu.scc>",
        "",
        "  // === FAST PATH: 0-DRAM-read LDS stash finalize (cnt_eq <= 1024) ===",
        "^fin_stash_init:",
        "  %ceq_v = v_mov_b32_copy %cnt_eq_s",
        "  %ceq_m1_s = s_sub_u32 %cnt_eq_s, %s_1",
        "  %ceq_m1_v = v_mov_b32_copy %ceq_m1_s",
        "  %c_mask24 = v_mov_b32 16777215",
        "  low.br ^fs_l(%s_0: reg<amdgpu.sgpr>)",
        "^fs_l(%fs_i0: reg<amdgpu.sgpr>):",
        "  %fs_m = s_cmp_lt_u32 %fs_i0, %cnt_eq_s",
        "  low.cond_br %fs_m, ^fs_b, ^em_d : reg<amdgpu.scc>",
        "^fs_b:",
        "  %fs_i0v = v_mov_b32_copy %fs_i0",
        "  %fs_i = v_add_u32 %fs_i0v, %tid",
        "  %fs_inb = v_cmp_lt_u32 %fs_i, %ceq_v",
        "  %fs_icl = v_min_u32 %fs_i, %ceq_m1_v",
        "  %fs_ix4 = v_lshlrev_b32_src0_inline %fs_icl, 2",
        "  %fs_rad = v_add_u32 %ad_stash, %fs_ix4",
        "  %fs_pk = ds_read_b32 %fs_rad",
        "  %fs_lsb6 = v_lshrrev_b32_src0_inline %fs_pk, 24",
        "  %fs_kidx = v_and_b32 %fs_pk, %c_mask24",
        "  %fs_gtm0 = v_cmp_gt_u32 %fs_lsb6, %th6_v",
        "  %fs_gtm = s_and_b64 %fs_gtm0, %fs_inb",
        "  %fs_gtlo = slice %fs_gtm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
        "  %fs_hasgt = s_cmp_gt_u32 %fs_gtlo, %s_0",
        "  low.cond_br %fs_hasgt, ^fs_gt, ^fs_ckeq : reg<amdgpu.scc>",
        "^fs_gt:",
        "  %fs_gcnt = s_bcnt1_i32_b32 %fs_gtlo",
        "  %fs_gcntv = v_mov_b32_copy %fs_gcnt",
        "  %fs_ginc = v_cndmask_b32 %zero_v, %fs_gcntv, %is_l0",
        "  %fs_gold = ds_add_rtn_u32 %ad_l0_gt, %fs_ginc",
        "  %fs_gbs = v_readfirstlane_b32 %fs_gold",
        "  %fs_gbv = v_mov_b32_copy %fs_gbs",
        "  %fs_gmv = v_mov_b32_copy %fs_gtlo",
        "  %fs_gpre = v_and_b32 %fs_gmv, %lane_lo_mask",
        "  %fs_grk = v_bcnt_u32_b32 %fs_gpre, %zero_v",
        "  %fs_gpos = v_add_u32 %fs_gbv, %fs_grk",
        "  %fs_gpx4 = v_lshlrev_b32_src0_inline %fs_gpos, 2",
        "  %fs_gwad0 = v_add_u32 %lds_base, %fs_gpx4",
        "  %fs_gwad = v_cndmask_b32 %ad_dummy_sout, %fs_gwad0, %fs_gtm",
        "  ds_write_b32 %fs_gwad, %fs_kidx",
        "  low.br ^fs_ckeq",
        "^fs_ckeq:",
        "  %fs_eqm0 = v_cmp_eq_i32 %fs_lsb6, %th6_v",
        "  %fs_eqm = s_and_b64 %fs_eqm0, %fs_inb",
        "  %fs_eqlo = slice %fs_eqm[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>",
        "  %fs_haseq = s_cmp_gt_u32 %fs_eqlo, %s_0",
        "  low.cond_br %fs_haseq, ^fs_eq, ^fs_dn : reg<amdgpu.scc>",
        "^fs_eq:",
        "  %fs_ecnt = s_bcnt1_i32_b32 %fs_eqlo",
        "  %fs_ecntv = v_mov_b32_copy %fs_ecnt",
        "  %fs_einc = v_cndmask_b32 %zero_v, %fs_ecntv, %is_l0",
        "  %fs_eold = ds_add_rtn_u32 %ad_l0_eq6, %fs_einc",
        "  %fs_ebs = v_readfirstlane_b32 %fs_eold",
        "  %fs_ebv = v_mov_b32_copy %fs_ebs",
        "  %fs_emv = v_mov_b32_copy %fs_eqlo",
        "  %fs_epre = v_and_b32 %fs_emv, %lane_lo_mask",
        "  %fs_erk = v_bcnt_u32_b32 %fs_epre, %zero_v",
        "  %fs_epos = v_add_u32 %fs_ebv, %fs_erk",
        "  %fs_efit = v_cmp_lt_u32 %fs_epos, %rem6_v",
        "  %fs_een = s_and_b64 %fs_eqm, %fs_efit",
        "  %fs_eslot = v_add_u32 %eq6_base_v, %fs_epos",
        "  %fs_eslx4 = v_lshlrev_b32_src0_inline %fs_eslot, 2",
        "  %fs_ewad0 = v_add_u32 %lds_base, %fs_eslx4",
        "  %fs_ewad = v_cndmask_b32 %ad_dummy_sout, %fs_ewad0, %fs_een",
        "  ds_write_b32 %fs_ewad, %fs_kidx",
        "  low.br ^fs_dn",
        "^fs_dn:",
        "  %fs_in = s_add_u32 %fs_i0, %s_256",
        "  low.br ^fs_l(%fs_in: reg<amdgpu.sgpr>)",
        "",
        "  // === EXACT OVERFLOW FALLBACK (cnt_eq > 1024): 100% tie-exact U16 re-scan ===",
        "^fin_fb_init:",
        "  %th10_sh6 = s_lshl_b32 %th10_s, %s_6",
        "  %th16_s = s_or_b32 %th10_sh6, %th6_s",
        "  %th10_p1 = s_add_u32 %th10_s, %s_1",
        "  %hi16_s = s_lshl_b32 %th10_p1, %s_6",
        "  %th16_v = v_mov_b32_copy %th16_s",
        "  %hi16_v = v_mov_b32_copy %hi16_s",
        "  low.br ^fb_f(%s_0: reg<amdgpu.sgpr>)",
        "^fb_f(%fb_j0: reg<amdgpu.sgpr>):",
        "  %fb_fm = s_cmp_lt_u32 %fb_j0, %hl_full",
        "  low.cond_br %fb_fm, ^fb_fb, ^fb_tl_init : reg<amdgpu.scc>",
        "^fb_fb:",
        "  %fb_j0x2 = s_lshl_b32 %fb_j0, %s_1",
        "  %fb_j0x2v = v_mov_b32_copy %fb_j0x2",
        "  %fb_b0 = v_add_u32 %sc_t_v, %fb_j0x2v",
        "  %fb_sad = v_add_u32 %fb_b0, %tid_x16",
        "  %fb_v4 = global_load_b128_saddr %fb_sad, %scores_base",
        "  %fb_j0v = v_mov_b32_copy %fb_j0",
        "  %fb_jbase = v_add_u32 %fb_j0v, %tid_x8",
    ])
    for c in range(4):
        L.append(f"  %fb_w{c} = slice %fb_v4[{c}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        ei = 2 * c
        if ei == 0:
            ek = "fb_jbase"
        else:
            L.append(f"  %fb_ci_{ei} = v_mov_b32 {ei}")
            L.append(f"  %fb_j{ei} = v_add_u32 %fb_jbase, %fb_ci_{ei}")
            ek = f"fb_j{ei}"
        L.append(f"  %fb_o{ei} = v_and_b32 %fb_w{c}, %c_ffff")
        emit_fb_elem(L, f"fbe_{ei}", f"fb_o{ei}", ek, None)
        oi = 2 * c + 1
        L.append(f"  %fb_ci_{oi} = v_mov_b32 {oi}")
        L.append(f"  %fb_j{oi} = v_add_u32 %fb_jbase, %fb_ci_{oi}")
        L.append(f"  %fb_o{oi} = v_lshrrev_b32_src0_inline %fb_w{c}, 16")
        emit_fb_elem(L, f"fbe_{oi}", f"fb_o{oi}", f"fb_j{oi}", None)
    L.extend([
        "  %fb_jn = s_add_u32 %fb_j0, %s_2048",
        "  low.br ^fb_f(%fb_jn: reg<amdgpu.sgpr>)",
        "^fb_tl_init:",
        "  low.br ^fb_tl(%hl_full: reg<amdgpu.sgpr>)",
        "^fb_tl(%fb_tj0: reg<amdgpu.sgpr>):",
        "  %fb_tm = s_cmp_lt_u32 %fb_tj0, %hist_len",
        "  low.cond_br %fb_tm, ^fb_tb, ^em_d : reg<amdgpu.scc>",
        "^fb_tb:",
        "  %fb_tj0v = v_mov_b32_copy %fb_tj0",
        "  %fb_tj = v_add_u32 %fb_tj0v, %tid",
        "  %fb_tinb = v_cmp_lt_u32 %fb_tj, %hl_v",
        "  %fb_tjcl = v_min_u32 %fb_tj, %hl_m1_v",
        "  %fb_tjx2 = v_lshlrev_b32_src0_inline %fb_tjcl, 1",
        "  %fb_tad = v_add_u32 %sc_t_v, %fb_tjx2",
        "  %fb_tu = global_load_u16_saddr %fb_tad, %scores_base",
    ])
    emit_fb_elem(L, "fbt", "fb_tu", "fb_tj", "fb_tinb")
    L.extend([
        "  %fb_tjn = s_add_u32 %fb_tj0, %s_256",
        "  low.br ^fb_tl(%fb_tjn: reg<amdgpu.sgpr>)",
        "",
        "  // === COALESCED WRITEOUT: sout[0..topk-1] + SWA + -1 pad ===",
        "^em_d:",
        "  s_barrier",
        "  %tk_v = v_mov_b32_copy %topk",
        "  %tot_v_r = v_mov_b32_copy %tot_len",
        "  %swst_v = v_mov_b32_copy %swa_start",
        "  low.br ^wloop(%s_0: reg<amdgpu.sgpr>)",
        "^wloop(%wc: reg<amdgpu.sgpr>):",
        "  %wmore = s_cmp_lt_u32 %wc, %out_stride",
        "  low.cond_br %wmore, ^wbody, ^ret : reg<amdgpu.scc>",
        "^wbody:",
        "  %wc_p256 = s_add_u32 %wc, %s_256",
        "  %w_full = s_cmp_le_u32 %wc_p256, %out_stride",
        "  low.cond_br %w_full, ^wfull, ^wtail : reg<amdgpu.scc>",
        "^wfull:",
        "  %wc_v = v_mov_b32_copy %wc",
        "  %col_w = v_add_u32 %wc_v, %tid",
        "  %is_tk = v_cmp_lt_u32 %col_w, %tk_v",
        "  %is_sw = v_cmp_lt_u32 %col_w, %tot_v_r",
        "  %rd_c = v_min_u32 %col_w, %c_2047",
        "  %rd_x4 = v_lshlrev_b32_src0_inline %rd_c, 2",
        "  %rd_ad = v_add_u32 %lds_base, %rd_x4",
        "  %tk_val = ds_read_b32 %rd_ad",
        "  %sw_off = v_sub_nc_u32 %col_w, %tk_v",
        "  %sw_val = v_add_u32 %swst_v, %sw_off",
        "  %w0 = v_cndmask_b32 %c_all1, %sw_val, %is_sw",
        "  %wfin = v_cndmask_b32 %w0, %tk_val, %is_tk",
        "  %wx4 = v_lshlrev_b32_src0_inline %col_w, 2",
        "  %wad = v_add_u32 %out_t_v, %wx4",
        "  global_store_b32_saddr %wad, %wfin, %out_idx_base",
        "  %wcn = s_add_u32 %wc, %s_256",
        "  low.br ^wloop(%wcn: reg<amdgpu.sgpr>)",
        "^wtail:",
        "  %is_w0_wt = s_cmp_eq_i32 %wv_s, %s_0",
        "  low.cond_br %is_w0_wt, ^wt_go, ^ret : reg<amdgpu.scc>",
        "^wt_go:",
        "  low.br ^wt_l(%wc: reg<amdgpu.sgpr>)",
        "^wt_l(%wi_s: reg<amdgpu.sgpr>):",
        "  %wtm = s_cmp_lt_u32 %wi_s, %out_stride",
        "  low.cond_br %wtm, ^wt_b, ^ret : reg<amdgpu.scc>",
        "^wt_b:",
        "  %wi_v = v_mov_b32_copy %wi_s",
        "  %wt_tk = v_cmp_lt_u32 %wi_v, %tk_v",
        "  %wt_sw = v_cmp_lt_u32 %wi_v, %tot_v_r",
        "  %wt_rc = v_min_u32 %wi_v, %c_2047",
        "  %wt_rx4 = v_lshlrev_b32_src0_inline %wt_rc, 2",
        "  %wt_rad = v_add_u32 %lds_base, %wt_rx4",
        "  %wt_tv = ds_read_b32 %wt_rad",
        "  %wt_so = v_sub_nc_u32 %wi_v, %tk_v",
        "  %wt_sv = v_add_u32 %swst_v, %wt_so",
        "  %wt_0 = v_cndmask_b32 %c_all1, %wt_sv, %wt_sw",
        "  %wt_f = v_cndmask_b32 %wt_0, %wt_tv, %wt_tk",
        "  %wt_x4 = s_lshl_b32 %wi_s, %s_2",
        "  %wt_ads = s_add_u32 %out_t_s, %wt_x4",
        "  %wt_adv = v_mov_b32_copy %wt_ads",
        "  global_store_b32_saddr %wt_adv, %wt_f, %out_idx_base",
        "  %win = s_add_u32 %wi_s, %s_1",
        "  low.br ^wt_l(%win: reg<amdgpu.sgpr>)",
        "^ret:",
        "  return",
        "}",
        "",
        'kernel.def export("dsa_idx_topk2048_u16_p35") @dsa_idx_topk2048_u16_p35(%T: index) {',
        "  %one = index.constant 1 : index",
        "  %b256 = index.constant 256 : index",
        "  kernel.launch.config workgroups(%T, %one, %one) workgroup_size(%b256, %one, %one) : index",
        "} launch(%scores: buffer, %pos: buffer, %dsa_idx_out: buffer, %dsa_lens_out: buffer, %score_stride: i32, %out_stride: i32, %topk: i32, %swa_win: i32) {",
        "  %tid = kernel.workitem.id<x> : index",
        "  %bx = kernel.workgroup.id<x> : index",
        "  %t32 = index.cast %tid : index to i32",
        "  %bx32 = index.cast %bx : index to i32",
        "  %tv = vector.splat %t32 : vector<1xi32>",
        "  low.invoke @w_dsa_idx_topk2048_u16_p35(%tv, %bx32, %scores, %pos, %dsa_idx_out, %dsa_lens_out, %score_stride, %out_stride, %topk, %swa_win)",
        "      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, i32, i32, i32, i32)",
        "  kernel.return",
        "}",
        "",
    ])
    return "\n".join(L)


def main():
    txt = build_score_kernel() + "\n" + build_topk_kernel()
    with open(OUT_PATH, "w") as f:
        f.write(txt)
    print(f"Wrote {OUT_PATH} ({len(txt.splitlines())} lines)")


if __name__ == "__main__":
    main()
