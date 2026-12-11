#!/usr/bin/env python3
"""
32-Core (8 cols x 4 rows) Native AIE2P HTR K=3 (w32soa4) On-Tile RDNA24 Dequant + s8x8 GEMM!
  - ZERO extra weight RAM: reads GPU's exact moe.w{1,3,2}_qw[expert_id] buffer directly (1.50 MiB/mat)!
  - ZERO L1 LUT: native AIE2P vmul.i16x32 RDNA24 hash (0/4096 silicon-verified bit-exact, cos=0.999966)!
  - ZERO CPU threads: 100% hardware DMA + 32-core AIE2P compute!

Usage: python3 kernels/xdna/gen_k3_rdna24_vsw.py <M: 128|256> <out_xdna> [srs_out=6]
"""
import os
import sys
import subprocess
import time

TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"


def emit_extract_one_k(k, tag):
    rel_start = (k + 1) * 3 - 16
    wi = rel_start >> 5
    bo = rel_start & 31
    wname = {-1: "m1", 0: "0", 1: "1", 2: "2"}
    lines = []
    if bo <= 16:
        sh = 16 - bo
        lines.append(f"  %{tag} = vsrs.2x.c-to-x.unsigned %C_{wname[wi]}, %sh_{sh}")
    else:
        lo_bits = bo - 16
        rsh = 32 - lo_bits
        lines.append(f"  %{tag}_u = vups.2x.x-to-c.unsigned %P_{wname[wi]}, %sh_{lo_bits}")
        lines.append(f"  %{tag}_hi = vsrs.2x.c-to-x.unsigned %{tag}_u, %sh_0")
        lines.append(f"  %{tag}_lo = vsrs.2x.c-to-x.unsigned %C_{wname[wi+1]}, %sh_{rsh}")
        lines.append(f"  %{tag} = vbor %{tag}_hi, %{tag}_lo")
    return lines


def emit_rdna24_hash_32(s_reg, out_v_reg, tag):
    return [
        f"  %{tag}_alo = vmul.i16x32 %{s_reg}, %v_alo, %c_m90",
        f"  %{tag}_lor = vsrs.trunc.s16x32 %{tag}_alo, %sh_0",
        f"  %{tag}_hic = vsrs.trunc.s16x32 %{tag}_alo, %sh_16",
        f"  %{tag}_xlo = vadd.16 %{tag}_lor, %v_blo",
        f"  %{tag}_pc  = vlt.u16x32.el.low32 %{tag}_xlo, %v_blo",
        f"  %{tag}_bh  = vsel.16.mask64 %v_bhi, %v_bhi1, %{tag}_pc",
        f"  %{tag}_ahi = vmul.i16x32 %{s_reg}, %v_ahi, %c_m90",
        f"  %{tag}_xhp = vsrs.trunc.s16x32 %{tag}_ahi, %sh_0",
        f"  %{tag}_xha = vadd.16 %{tag}_xhp, %{tag}_hic",
        f"  %{tag}_xhi = vadd.16 %{tag}_xha, %{tag}_bh",
        f"  %{tag}_b0  = vband %{tag}_xlo, %v_ff",
        f"  %{tag}_ls  = vshift %{tag}_xlo, %{tag}_xlo, %c_by1",
        f"  %{tag}_b1  = vband %{tag}_ls, %v_ff",
        f"  %{tag}_b2  = vband %{tag}_xhi, %v_ff",
        f"  %{tag}_hs  = vshift %{tag}_xhi, %{tag}_xhi, %c_by1",
        f"  %{tag}_b3  = vband %{tag}_hs, %v_ff",
        f"  %{tag}_va  = vadd.16 %{tag}_b0, %{tag}_b1",
        f"  %{tag}_vb  = vadd.16 %{tag}_b2, %{tag}_b3",
        f"  %{tag}_vs  = vadd.16 %{tag}_va, %{tag}_vb",
        f"  %{out_v_reg} = vsub.16 %{tag}_vs, %v_508",
    ]


def emit_deq_k3_8x64():
    needed_shifts = set([0, 2, 16])
    for k in range(32):
        rel = (k + 1) * 3 - 16
        bo = rel & 31
        if bo <= 16:
            needed_shifts.add(16 - bo)
        else:
            needed_shifts.add(bo - 16)
            needed_shifts.add(32 - (bo - 16))

    lines = [
        "low.func.def target<amd.xdna.aie2p.core>(@core) @deq_k3_8x64(",
        "    %p_in_base: reg<aie2p.ep>, %in_off: reg<aie2p.er>, %g_off: reg<aie2p.er>, %qh_off: reg<aie2p.er>, %p_out_base: reg<aie2p.ep>, %out_off: reg<aie2p.er>) asm {",
        "  %m_in   = mov.modifier %in_off",
        "  %p_in   = padds.modifier %p_in_base, %m_in",
        "  %m_out  = mov.modifier %out_off",
        "  %p_out  = padds.modifier %p_out_base, %m_out",
        "  %c64_r  = mov.short 64",
        "  %c512_r = mov.short 512",
        "  %qh_oth = sub %c64_r, %qh_off",
        "  %off_p0 = add.nc %g_off, %qh_off",
        "  %off_p1 = add.nc %off_p0, %c512_r",
        "  %off_p2 = add.nc %off_p1, %c512_r",
        "  %off_po0 = add.nc %g_off, %qh_oth",
        "  %off_po1 = add.nc %off_po0, %c512_r",
        "  %off_po2 = add.nc %off_po1, %c512_r",
        "  %m_p0 = mov.modifier %off_p0",
        "  %m_p1 = mov.modifier %off_p1",
        "  %m_p2 = mov.modifier %off_p2",
        "  %m_po = mov.modifier %off_po2",
        "  %p_in_c1 = copy %p_in : reg<aie2p.ep> -> reg<aie2p.ep>",
        "  %p_in_c2 = copy %p_in : reg<aie2p.ep> -> reg<aie2p.ep>",
        "  %p_in_c3 = copy %p_in : reg<aie2p.ep> -> reg<aie2p.ep>",
        "  %ptr0 = padds.modifier %p_in, %m_p0",
        "  %ptr1 = padds.modifier %p_in_c1, %m_p1",
        "  %ptr2 = padds.modifier %p_in_c2, %m_p2",
        "  %ptro = padds.modifier %p_in_c3, %m_po",
        "  %P_0  = vlda.512.i8x64 %ptr0, 0",
        "  %P_1  = vlda.512.i8x64 %ptr1, 0",
        "  %P_2  = vlda.512.i8x64 %ptr2, 0",
        "  %P_2o = vlda.512.i8x64 %ptro, 0",
        "  %c_by48 = mova.i32 48",
        "  %P_m1 = vshift %P_2o, %P_2, %c_by48",
        "  %c_alo  = mov.i32 27359",
        "  %v_alo  = vbcst.16 %c_alo",
        "  %c_ahi  = mov.short 223",
        "  %v_ahi  = vbcst.16 %c_ahi",
        "  %c_blo  = mov.i32 18819",
        "  %v_blo  = vbcst.16 %c_blo",
        "  %c_bhi  = mov.short 3",
        "  %v_bhi  = vbcst.16 %c_bhi",
        "  %c_bhi1 = mov.short 4",
        "  %v_bhi1 = vbcst.16 %c_bhi1",
        "  %c_m90  = mova.i32 90",
        "  %c_by1  = mova.i32 1",
        "  %c_cm0  = mova.i32 0",
        "  %c_cm2  = mova.i32 2",
        "  %c_cm10 = mova.i32 10",
        "  %c_cm11 = mova.i32 11",
        "  %c_cm14 = mova.i32 14",
        "  %c_cm15 = mova.i32 15",
        "  %c_cm46 = mova.i32 46",
        "  %c_ff   = mov.short 255",
        "  %v_ff   = vbcst.16 %c_ff",
        "  %c_508  = mov.short 508",
        "  %v_508  = vbcst.16 %c_508",
    ]
    for sh in sorted(needed_shifts):
        lines.append(f"  %sh_{sh} = mov.shift {sh}")

    lines.extend([
        "  set.saturation 0",
        "  set.ups-mode 1",
        "  set.srs-mode 1",
        "  set.rounding 0",
        "  %C_m1 = vups.2x.x-to-c.unsigned %P_m1, %sh_0",
        "  %C_0  = vups.2x.x-to-c.unsigned %P_0, %sh_0",
        "  %C_1  = vups.2x.x-to-c.unsigned %P_1, %sh_0",
        "  %C_2  = vups.2x.x-to-c.unsigned %P_2, %sh_0",
    ])

    po = "%p_out"
    for k8h in range(2):
        # Phase A: Extract + RDNA24 hash ALL 8 columns (4 pairs) with ZERO control-reg mode switches!
        lines.extend([
            "  set.saturation 0",
            "  set.ups-mode 1",
            "  set.srs-mode 1",
            "  set.rounding 0",
        ])
        for cp in range(4):
            c0 = k8h * 8 + cp * 2
            c1 = c0 + 1
            tg = f"h{k8h}_p{cp}"
            lines.extend(emit_extract_one_k(c0, f"{tg}_e0"))
            lines.extend(emit_extract_one_k(16 + c0, f"{tg}_o0"))
            lines.append(f"  %{tg}_e0s = vshuffle %{tg}_e0, %{tg}_e0, %c_cm2")
            lines.append(f"  %{tg}_o0s = vshuffle %{tg}_o0, %{tg}_o0, %c_cm2")
            lines.append(f"  %{tg}_s0  = vshuffle %{tg}_e0s, %{tg}_o0s, %c_cm14")
            lines.extend(emit_rdna24_hash_32(f"{tg}_s0", f"{tg}_v0", f"{tg}_r0"))

            lines.extend(emit_extract_one_k(c1, f"{tg}_e1"))
            lines.extend(emit_extract_one_k(16 + c1, f"{tg}_o1"))
            lines.append(f"  %{tg}_e1s = vshuffle %{tg}_e1, %{tg}_e1, %c_cm2")
            lines.append(f"  %{tg}_o1s = vshuffle %{tg}_o1, %{tg}_o1, %c_cm2")
            lines.append(f"  %{tg}_s1  = vshuffle %{tg}_e1s, %{tg}_o1s, %c_cm14")
            lines.extend(emit_rdna24_hash_32(f"{tg}_s1", f"{tg}_v1", f"{tg}_r1"))

        # Phase B: Switch to sat=1, ups=0, srs=0 ONCE per k8h (instead of 4x!) and pack all 4 pairs -> 4 x 8x8 blocks!
        lines.extend([
            "  set.saturation 1",
            "  set.ups-mode 0",
            "  set.srs-mode 0",
        ])
        for cp in range(4):
            tg = f"h{k8h}_p{cp}"
            lines.extend([
                f"  %{tg}_u0  = vups.2x.x-to-c.signed %{tg}_v0, %sh_0",
                f"  %{tg}_u1  = vups.2x.x-to-c.signed %{tg}_v1, %sh_0",
                f"  %{tg}_q0  = vsrs.2x.c-to-x.signed %{tg}_u0, %sh_2",
                f"  %{tg}_q1  = vsrs.2x.c-to-x.signed %{tg}_u1, %sh_2",
                f"  %{tg}_q64 = vshuffle %{tg}_q0, %{tg}_q1, %c_cm0",
                f"  %{tg}_tr  = vshuffle %{tg}_q64, %{tg}_q64, %c_cm46",
            ])

        lines.extend([
            f"  %h{k8h}_a0 = vshuffle %h{k8h}_p0_tr, %h{k8h}_p1_tr, %c_cm14",
            f"  %h{k8h}_a1 = vshuffle %h{k8h}_p0_tr, %h{k8h}_p1_tr, %c_cm15",
            f"  %h{k8h}_b0 = vshuffle %h{k8h}_p2_tr, %h{k8h}_p3_tr, %c_cm14",
            f"  %h{k8h}_b1 = vshuffle %h{k8h}_p2_tr, %h{k8h}_p3_tr, %c_cm15",
            f"  %h{k8h}_w01_lo = vshuffle %h{k8h}_a0, %h{k8h}_a1, %c_cm14",
            f"  %h{k8h}_w23_lo = vshuffle %h{k8h}_a0, %h{k8h}_a1, %c_cm15",
            f"  %h{k8h}_w01_hi = vshuffle %h{k8h}_b0, %h{k8h}_b1, %c_cm14",
            f"  %h{k8h}_w23_hi = vshuffle %h{k8h}_b0, %h{k8h}_b1, %c_cm15",
            f"  %h{k8h}_W0 = vshuffle %h{k8h}_w01_lo, %h{k8h}_w01_hi, %c_cm10",
            f"  %h{k8h}_W1 = vshuffle %h{k8h}_w01_lo, %h{k8h}_w01_hi, %c_cm11",
            f"  %h{k8h}_W2 = vshuffle %h{k8h}_w23_lo, %h{k8h}_w23_hi, %c_cm10",
            f"  %h{k8h}_W3 = vshuffle %h{k8h}_w23_lo, %h{k8h}_w23_hi, %c_cm11",
            f"  %po_{k8h}_0 = vst.512.i8x64.post %h{k8h}_W0, {po}, 64",
            f"  %po_{k8h}_1 = vst.512.i8x64.post %h{k8h}_W1, %po_{k8h}_0, 64",
            f"  %po_{k8h}_2 = vst.512.i8x64.post %h{k8h}_W2, %po_{k8h}_1, 64",
            f"  %po_{k8h}_3 = vst.512.i8x64.post %h{k8h}_W3, %po_{k8h}_2, 64",
        ])
        po = f"%po_{k8h}_3"

    lines.append("  return")
    lines.append("}")
    return "\n".join(lines)


def emit_gemm_k3_m_16x256(m_core, mode, sh_in, sh_out):
    n_mp = m_core // 16
    fname = f"@gk3_m{m_core}_{mode}_{sh_in}_{sh_out}"
    L = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) {fname}(",
        f"    %px_buf: reg<aie2p.ep>, %x_off_r: reg<aie2p.er>,",
        f"    %pw01_buf: reg<aie2p.ep>, %pw23_buf: reg<aie2p.ep>, %w_slot_r: reg<aie2p.er>,",
        f"    %py_buf: reg<aie2p.ep>, %y_off_r: reg<aie2p.er>) asm {{",
        f"  %mx = mov.modifier %x_off_r",
        f"  %px0 = padds.modifier %px_buf, %mx",
        f"  %mw = mov.modifier %w_slot_r",
        f"  %pw01_0 = padds.modifier %pw01_buf, %mw",
        f"  %pw23_0 = padds.modifier %pw23_buf, %mw",
        f"  %my = mov.modifier %y_off_r",
        f"  %py0 = padds.modifier %py_buf, %my",
        f"  %mode = mova.i32 776",
        f"  set.ups-mode 0",
        f"  set.srs-mode 0",
        f"  set.saturation 1",
        f"  set.rounding 12",
        f"  %sh_in  = mov.shift {sh_in}",
        f"  %sh_out = mov.shift {sh_out}",
        f"  %c512 = mov.short 512",
        f"  %m512 = mov.modifier %c512",
        f"  %cm1024 = mova.i32 -1024",
        f"  %cm2048 = add.nc %cm1024, %cm1024",
        f"  %mm2048 = mov.modifier %cm2048",
        f"  %i0 = mov.short 0",
        f"  %i1 = mov.short 1",
        f"  %imp = mov.short {n_mp}",
    ]
    if mode != "first":
        L.append("  %pyw0 = copy %py0 : reg<aie2p.ep> -> reg<aie2p.ep>")
        L.append("  low.br ^mhdr(%i0: reg<aie2p.er>, %px0: reg<aie2p.ep>, %pw01_0: reg<aie2p.ep>, %pw23_0: reg<aie2p.ep>, %py0: reg<aie2p.ep>, %pyw0: reg<aie2p.ep>)")
        L.append("^mhdr(%mi: reg<aie2p.er>, %px: reg<aie2p.ep>, %pw01: reg<aie2p.ep>, %pw23: reg<aie2p.ep>, %pyr: reg<aie2p.ep>, %pyw: reg<aie2p.ep>):")
    else:
        L.append("  low.br ^mhdr(%i0: reg<aie2p.er>, %px0: reg<aie2p.ep>, %pw01_0: reg<aie2p.ep>, %pw23_0: reg<aie2p.ep>, %py0: reg<aie2p.ep>)")
        L.append("^mhdr(%mi: reg<aie2p.er>, %px: reg<aie2p.ep>, %pw01: reg<aie2p.ep>, %pw23: reg<aie2p.ep>, %pyw: reg<aie2p.ep>):")
    L.extend([
        "  %mc = lt %mi, %imp",
        "  low.cond_br %mc, ^mbody, ^mdone : reg<aie2p.er>",
        "^mbody:",
    ])

    px = "%px"
    pyr = "%pyr"
    pyw = "%pyw"
    if mode == "first":
        L.append("  %z0 = acc.clear.i32x64")
        a00 = a01 = a10 = a11 = "%z0"
    else:
        accs = []
        for ai in range(4):
            L.append(f"  %lc0_{ai}, %pr1_{ai} = vlda.ups.2x.x-to-c.signed.post %sh_in, {pyr}, 64")
            L.append(f"  %lc1_{ai}, %pr2_{ai} = vlda.ups.2x.x-to-c.signed.post %sh_in, %pr1_{ai}, 64")
            L.append(f"  %la_{ai} = concat(%lc0_{ai}, %lc1_{ai}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            pyr = f"%pr2_{ai}"
            accs.append(f"%la_{ai}")
        a00, a01, a10, a11 = accs

    # First half: g = 0, 1 from %pw01 (2048 B)
    L.append("  %p01_1_c = copy %pw01 : reg<aie2p.ep> -> reg<aie2p.ep>")
    L.append("  %p01_1_0 = padds.modifier %p01_1_c, %m512")
    pw0, pw1 = "%pw01", "%p01_1_0"
    for g in range(2):
        for k8 in range(8):
            tk = f"g{g}_k{k8}"
            L.append(f"  %x0_{tk}, %pxa_{tk} = vlda.512.i8x64.post {px}, 64")
            L.append(f"  %x1_{tk}, %pxb_{tk} = vlda.512.i8x64.post %pxa_{tk}, 64")
            L.append(f"  %w0_{tk}, %pw0n_{tk} = vldb.512.i8x64.post {pw0}, 64")
            L.append(f"  %w1_{tk}, %pw1n_{tk} = vldb.512.i8x64.post {pw1}, 64")
            px, pw0, pw1 = f"%pxb_{tk}", f"%pw0n_{tk}", f"%pw1n_{tk}"
            L.append(f"  %a00_{tk} = mma.s8s8.m8n8k8 {a00}, %x0_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a01_{tk} = mma.s8s8.m8n8k8 {a01}, %x0_{tk}, %w1_{tk}, %mode")
            L.append(f"  %a10_{tk} = mma.s8s8.m8n8k8 {a10}, %x1_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a11_{tk} = mma.s8s8.m8n8k8 {a11}, %x1_{tk}, %w1_{tk}, %mode")
            a00, a01, a10, a11 = f"%a00_{tk}", f"%a01_{tk}", f"%a10_{tk}", f"%a11_{tk}"
        if g == 0:
            L.append("  %pw0_j0 = padds.modifier " + pw0 + ", %m512")
            L.append("  %pw1_j0 = padds.modifier " + pw1 + ", %m512")
            pw0, pw1 = "%pw0_j0", "%pw1_j0"
        else:
            L.append("  %p01_end = padds.modifier " + pw0 + ", %m512")
            L.append("  %p01_rew = padds.modifier %p01_end, %mm2048")
            pw01_next = "%p01_rew"

    # Second half: g = 2, 3 from %pw23 (2048 B)
    L.append("  %p23_1_c = copy %pw23 : reg<aie2p.ep> -> reg<aie2p.ep>")
    L.append("  %p23_1_0 = padds.modifier %p23_1_c, %m512")
    pw0, pw1 = "%pw23", "%p23_1_0"
    for g in range(2, 4):
        for k8 in range(8):
            tk = f"g{g}_k{k8}"
            L.append(f"  %x0_{tk}, %pxa_{tk} = vlda.512.i8x64.post {px}, 64")
            L.append(f"  %x1_{tk}, %pxb_{tk} = vlda.512.i8x64.post %pxa_{tk}, 64")
            L.append(f"  %w0_{tk}, %pw0n_{tk} = vldb.512.i8x64.post {pw0}, 64")
            L.append(f"  %w1_{tk}, %pw1n_{tk} = vldb.512.i8x64.post {pw1}, 64")
            px, pw0, pw1 = f"%pxb_{tk}", f"%pw0n_{tk}", f"%pw1n_{tk}"
            L.append(f"  %a00_{tk} = mma.s8s8.m8n8k8 {a00}, %x0_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a01_{tk} = mma.s8s8.m8n8k8 {a01}, %x0_{tk}, %w1_{tk}, %mode")
            L.append(f"  %a10_{tk} = mma.s8s8.m8n8k8 {a10}, %x1_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a11_{tk} = mma.s8s8.m8n8k8 {a11}, %x1_{tk}, %w1_{tk}, %mode")
            a00, a01, a10, a11 = f"%a00_{tk}", f"%a01_{tk}", f"%a10_{tk}", f"%a11_{tk}"
        if g == 2:
            L.append("  %pw0_j2 = padds.modifier " + pw0 + ", %m512")
            L.append("  %pw1_j2 = padds.modifier " + pw1 + ", %m512")
            pw0, pw1 = "%pw0_j2", "%pw1_j2"
        else:
            L.append("  %p23_end = padds.modifier " + pw0 + ", %m512")
            L.append("  %p23_rew = padds.modifier %p23_end, %mm2048")
            pw23_next = "%p23_rew"

    for ai, av in enumerate([a00, a01, a10, a11]):
        st = f"s{ai}"
        L.append(f"  %s0_{st} = slice {av}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        L.append(f"  %s1_{st} = slice {av}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        L.append(f"  %s2_{st} = slice {av}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        L.append(f"  %s3_{st} = slice {av}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        L.append(f"  %sc0_{st} = concat(%s0_{st}, %s1_{st}) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
        L.append(f"  %sc1_{st} = concat(%s2_{st}, %s3_{st}) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
        L.append(f"  %sp1_{st} = vst.srs.2x.c-to-x.signed.post %sc0_{st}, %sh_out, {pyw}, 64")
        L.append(f"  %sp2_{st} = vst.srs.2x.c-to-x.signed.post %sc1_{st}, %sh_out, %sp1_{st}, 64")
        pyw = f"%sp2_{st}"

    L.append("  %mn = add.nc %mi, %i1")
    if mode != "first":
        L.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {pw01_next}: reg<aie2p.ep>, {pw23_next}: reg<aie2p.ep>, {pyr}: reg<aie2p.ep>, {pyw}: reg<aie2p.ep>)")
    else:
        L.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {pw01_next}: reg<aie2p.ep>, {pw23_next}: reg<aie2p.ep>, {pyw}: reg<aie2p.ep>)")
    L.extend(["^mdone:", "  return", "}"])
    return "\n".join(L)


def gen_kernel(M=128, srs_out=6):
    assert M in (128, 256)
    m_core = M // 4             # 32 or 64
    x_rec_b = m_core * 256      # 8192 (M=128) or 16384 (M=256)
    y_mt_b = m_core * 16 * 2    # 1024 (M=128) or 2048 (M=256)
    y_tot_b = y_mt_b * 16       # 16384 (M=128) or 32768 (M=256)
    w_rec_b = 1536
    func_name = f"k3_rdna24_m{M}_2048x2048"
    sh_mid = 5

    deq_fn = emit_deq_k3_8x64()
    g_first = emit_gemm_k3_m_16x256(m_core, "first", sh_mid, sh_mid)
    g_acc   = emit_gemm_k3_m_16x256(m_core, "acc", sh_mid, sh_mid)
    g_last  = emit_gemm_k3_m_16x256(m_core, "last", sh_mid, srs_out)

    ingress_x = f"""func.def inline @ingress_x(%x: buffer, %xl2: channel<tile<{x_rec_b}xi8>>, %base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %cs = index.constant {x_rec_b} : index
  scf.for %i = [%c0 to %c8 step %c1] {{
    %w, %v = channel.reserve %xl2 : channel<tile<{x_rec_b}xi8>> -> (write<tile<{x_rec_b}xi8>>, view<{x_rec_b}xi8>)
    %d = index.mul %i, %cs : index
    %b = index.add %base, %d : index
    %o = index.cast %b : index to offset
    %e = buffer.view %x[%o] : buffer -> view<{x_rec_b}xi8>
    %cp = kernel.async.copy %e to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{x_rec_b}xi8> to view<{x_rec_b}xi8> -> kernel.async.token
    %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %g {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<{x_rec_b}xi8>>
  }}
  func.return
}}"""

    fan9_t = ", ".join([f"read<tile<{x_rec_b}xi8>>"] * 9)
    dst8_args = ", ".join([f"%d{c}: channel<tile<{x_rec_b}xi8>>" for c in range(8)])
    fx = [
        f"func.def inline @fanout_x8(%src: channel<tile<{x_rec_b}xi8>>, {dst8_args}) {{",
        f"  %c0 = index.constant 0 : index",
        f"  %c1 = index.constant 1 : index",
        f"  %c16 = index.constant 16 : index",
    ]
    for i in range(8):
        fx.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<{x_rec_b}xi8>> -> (read<tile<{x_rec_b}xi8>>, view<{x_rec_b}xi8>)")
    iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<{x_rec_b}xi8>>" for i in range(8)])
    ret_types = ", ".join([f"read<tile<{x_rec_b}xi8>>"] * 8)
    last_outs = ", ".join([f"%last{i}" for i in range(8)])
    fx.append(f"  {last_outs} = scf.for %mt = [%c0 to %c16 step %c1]({iter_args}) -> ({ret_types}) {{")
    for i in range(8):
        outs = ", ".join([f"%k{i}"] + [f"%o{i}_{c}" for c in range(8)])
        fx.append(f"    {outs} = channel.fanout %h{i} : read<tile<{x_rec_b}xi8>> -> ({fan9_t})")
        for c in range(8):
            fx.append(f"    %w{i}_{c}, %wp{i}_{c} = channel.reserve %d{c} : channel<tile<{x_rec_b}xi8>> -> (write<tile<{x_rec_b}xi8>>, view<{x_rec_b}xi8>)")
        for c in range(8):
            fx.append(f"    channel.copy %o{i}_{c} -> %w{i}_{c} : read<tile<{x_rec_b}xi8>>, write<tile<{x_rec_b}xi8>>")
    fx.append("    scf.yield " + ", ".join([f"%k{i}" for i in range(8)]) + f" : {ret_types}\n  }}")
    for i in range(8):
        fx.append(f"  channel.release %last{i} : read<tile<{x_rec_b}xi8>>")
    fx.extend(["  func.return", "}"])
    fan_x = "\n".join(fx)

    ingress_w = f"""func.def inline @ingress_w(%w: buffer, %wl2: channel<tile<{w_rec_b}xi8>>, %base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %cs = index.constant {w_rec_b} : index
  scf.for %i = [%c0 to %c128 step %c1] {{
    %wt, %v = channel.reserve %wl2 : channel<tile<{w_rec_b}xi8>> -> (write<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    %d = index.mul %i, %cs : index
    %b = index.add %base, %d : index
    %o = index.cast %b : index to offset
    %e = buffer.view %w[%o] : buffer -> view<{w_rec_b}xi8>
    %cp = kernel.async.copy %e to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_rec_b}xi8> to view<{w_rec_b}xi8> -> kernel.async.token
    %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %g {{newer_groups = 0}} : kernel.async.group
    channel.publish %wt : write<tile<{w_rec_b}xi8>>
  }}
  func.return
}}"""

    fan4_t = ", ".join([f"read<tile<{w_rec_b}xi8>>"] * 4)
    fan_w = f"""func.def inline @fanout_w4(%src: channel<tile<{w_rec_b}xi8>>, %d0: channel<tile<{w_rec_b}xi8>>, %d1: channel<tile<{w_rec_b}xi8>>, %d2: channel<tile<{w_rec_b}xi8>>, %d3: channel<tile<{w_rec_b}xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  scf.for %i = [%c0 to %c128 step %c1] {{
    %r, %v = channel.acquire %src : channel<tile<{w_rec_b}xi8>> -> (read<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    %o0, %o1, %o2, %o3 = channel.fanout %r : read<tile<{w_rec_b}xi8>> -> ({fan4_t})
    %w0, %p0 = channel.reserve %d0 : channel<tile<{w_rec_b}xi8>> -> (write<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    %w1, %p1 = channel.reserve %d1 : channel<tile<{w_rec_b}xi8>> -> (write<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    %w2, %p2 = channel.reserve %d2 : channel<tile<{w_rec_b}xi8>> -> (write<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    %w3, %p3 = channel.reserve %d3 : channel<tile<{w_rec_b}xi8>> -> (write<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
    channel.copy %o0 -> %w0 : read<tile<{w_rec_b}xi8>>, write<tile<{w_rec_b}xi8>>
    channel.copy %o1 -> %w1 : read<tile<{w_rec_b}xi8>>, write<tile<{w_rec_b}xi8>>
    channel.copy %o2 -> %w2 : read<tile<{w_rec_b}xi8>>, write<tile<{w_rec_b}xi8>>
    channel.copy %o3 -> %w3 : read<tile<{w_rec_b}xi8>>, write<tile<{w_rec_b}xi8>>
  }}
  func.return
}}"""

    x_slots = 2 if M == 128 else 1

    # Pair-split dequant: even rows dequant g={0,1} (4 calls -> 2048 B), odd rows dequant g={2,3} (4 calls -> 2048 B)
    # Double-buffered across nq%2 (slot 0 = offset 0, slot 1 = offset 2048) -> ONLY 1 sync per nq!
    def emit_deq_calls(is_even, w_off_var, slot_idx):
        gs = (0, 1) if is_even else (2, 3)
        lines = []
        for gi, g in enumerate(gs):
            for qh in range(2):
                lines.append(f"      low.invoke @deq_k3_8x64(%ws, {w_off_var}, %go_{g}, %qo_{qh}, %wdeq, %do_{slot_idx}_{gi}_{qh}) : (buffer, i32, i32, i32, buffer, i32)")
        return "\n".join(lines)

    def emit_sync(is_even, tag):
        if is_even:
            return (
                f"    %srw_{tag}, %srv_{tag} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)\n"
                f"    channel.publish %srw_{tag} : write<tile<64xi8>>\n"
                f"    %srr_{tag}, %srv2_{tag} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)\n"
                f"    channel.release %srr_{tag} : read<tile<64xi8>>"
            )
        else:
            return (
                f"    %srr_{tag}, %srv2_{tag} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)\n"
                f"    channel.release %srr_{tag} : read<tile<64xi8>>\n"
                f"    %srw_{tag}, %srv_{tag} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)\n"
                f"    channel.publish %srw_{tag} : write<tile<64xi8>>"
            )

    def emit_nq_steps(is_even):
        w01_buf = "%wdeq" if is_even else "%wdeq_nbr"
        w23_buf = "%wdeq_nbr" if is_even else "%wdeq"
        steps = []
        for nq_idx in range(8):
            fn_sym = (f"@gk3_m{m_core}_first_{sh_mid}_{sh_mid}" if nq_idx == 0 else
                      (f"@gk3_m{m_core}_last_{sh_mid}_{srs_out}" if nq_idx == 7 else
                       f"@gk3_m{m_core}_acc_{sh_mid}_{sh_mid}"))
            w_off = "%c0_i" if (nq_idx % 2 == 0) else "%c1536_i"
            x_off = "%c0_i" if (x_slots == 1 or nq_idx % 2 == 0) else "%cxrec_i"
            slot_idx = nq_idx % 2
            w_slot_off = "%c0_i" if slot_idx == 0 else "%c2048_i"
            tg = f"nq{nq_idx}"
            steps.append(f"""    %rx_{tg}, %vx_{tg} = channel.acquire %xc : channel<tile<{x_rec_b}xi8>> -> (read<tile<{x_rec_b}xi8>>, view<{x_rec_b}xi8>)
    %rw_{tg}, %vw_{tg} = channel.acquire %wc : channel<tile<{w_rec_b}xi8>> -> (read<tile<{w_rec_b}xi8>>, view<{w_rec_b}xi8>)
{emit_deq_calls(is_even, w_off, slot_idx)}
    channel.release %rw_{tg} : read<tile<{w_rec_b}xi8>>
{emit_sync(is_even, tg)}
    low.invoke {fn_sym}(%xs, {x_off}, {w01_buf}, {w23_buf}, {w_slot_off}, %ys, %y_off_i) : (buffer, i32, buffer, buffer, i32, buffer, i32)
    channel.release %rx_{tg} : read<tile<{x_rec_b}xi8>>""")
        return "\n".join(steps)

    deq_consts = [f"  %go_{g} = scalar.constant {g * 128} : i32" for g in range(4)]
    deq_consts += ["  %qo_0 = scalar.constant 0 : i32", "  %qo_1 = scalar.constant 64 : i32"]
    for slot_idx in range(2):
        for gi in range(2):
            for qh in range(2):
                deq_consts.append(f"  %do_{slot_idx}_{gi}_{qh} = scalar.constant {slot_idx * 2048 + (gi * 2 + qh) * 512} : i32")

    copy_y_iters = y_tot_b // 1024
    copy_y_fn = f"""low.func.def target<amd.xdna.aie2p.core>(@core) @copy_y(
    %src: reg<aie2p.ep>, %dst: reg<aie2p.ep>) asm {{
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short {copy_y_iters}
  low.br ^chdr(%i0: reg<aie2p.er>, %src: reg<aie2p.ep>, %dst: reg<aie2p.ep>)
^chdr(%ci: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pd: reg<aie2p.ep>):
  %cc = lt %ci, %it
  low.cond_br %cc, ^cbody, ^cdone : reg<aie2p.er>
^cbody:
  %v0, %ps1 = vlda.512.i8x64.post %ps, 64
  %pd1 = vst.512.i8x64.post %v0, %pd, 64
  %v1, %ps2 = vlda.512.i8x64.post %ps1, 64
  %pd2 = vst.512.i8x64.post %v1, %pd1, 64
  %v2, %ps3 = vlda.512.i8x64.post %ps2, 64
  %pd3 = vst.512.i8x64.post %v2, %pd2, 64
  %v3, %ps4 = vlda.512.i8x64.post %ps3, 64
  %pd4 = vst.512.i8x64.post %v3, %pd3, 64
  %v4, %ps5 = vlda.512.i8x64.post %ps4, 64
  %pd5 = vst.512.i8x64.post %v4, %pd4, 64
  %v5, %ps6 = vlda.512.i8x64.post %ps5, 64
  %pd6 = vst.512.i8x64.post %v5, %pd5, 64
  %v6, %ps7 = vlda.512.i8x64.post %ps6, 64
  %pd7 = vst.512.i8x64.post %v6, %pd6, 64
  %v7, %ps8 = vlda.512.i8x64.post %ps7, 64
  %pd8 = vst.512.i8x64.post %v7, %pd7, 64
  %v8, %ps9 = vlda.512.i8x64.post %ps8, 64
  %pd9 = vst.512.i8x64.post %v8, %pd8, 64
  %v9, %ps10 = vlda.512.i8x64.post %ps9, 64
  %pd10 = vst.512.i8x64.post %v9, %pd9, 64
  %v10, %ps11 = vlda.512.i8x64.post %ps10, 64
  %pd11 = vst.512.i8x64.post %v10, %pd10, 64
  %v11, %ps12 = vlda.512.i8x64.post %ps11, 64
  %pd12 = vst.512.i8x64.post %v11, %pd11, 64
  %v12, %ps13 = vlda.512.i8x64.post %ps12, 64
  %pd13 = vst.512.i8x64.post %v12, %pd12, 64
  %v13, %ps14 = vlda.512.i8x64.post %ps13, 64
  %pd14 = vst.512.i8x64.post %v13, %pd13, 64
  %v14, %ps15 = vlda.512.i8x64.post %ps14, 64
  %pd15 = vst.512.i8x64.post %v14, %pd14, 64
  %v15, %ps16 = vlda.512.i8x64.post %ps15, 64
  %pd16 = vst.512.i8x64.post %v15, %pd15, 64
  %cn = add.nc %ci, %i1
  low.br ^chdr(%cn: reg<aie2p.er>, %ps16: reg<aie2p.ep>, %pd16: reg<aie2p.ep>)
^cdone:
  return
}}"""

    worker_odd = f"""func.def inline @worker_odd(
    %xs: buffer, %ws: buffer, %wdeq: buffer, %wdeq_nbr: buffer, %ys: buffer,
    %xc: channel<tile<{x_rec_b}xi8>>, %wc: channel<tile<{w_rec_b}xi8>>, %yc: channel<tile<{y_tot_b}xi8>>,
    %tok_tx: channel<tile<64xi8>>, %tok_rx: channel<tile<64xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %c0_i = scalar.constant 0 : i32
  %c1536_i = scalar.constant 1536 : i32
  %c2048_i = scalar.constant 2048 : i32
  %cxrec_i = scalar.constant {x_rec_b} : i32
  %cymt_idx = index.constant {y_mt_b} : index
{chr(10).join(deq_consts)}
  %yw, %yv = channel.reserve %yc : channel<tile<{y_tot_b}xi8>> -> (write<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  scf.for %mt = [%c0 to %c16 step %c1] {{
    %y_idx = index.mul %mt, %cymt_idx : index
    %y_off_i = index.cast %y_idx : index to i32
{emit_nq_steps(False)}
  }}
{emit_sync(False, "end")}
  channel.publish %yw : write<tile<{y_tot_b}xi8>>
  func.return
}}"""

    worker_even = f"""func.def inline @worker_even(
    %xs: buffer, %ws: buffer, %wdeq: buffer, %wdeq_nbr: buffer, %ys: buffer, %ys_nbr: buffer,
    %xc: channel<tile<{x_rec_b}xi8>>, %wc: channel<tile<{w_rec_b}xi8>>,
    %yc: channel<tile<{y_tot_b}xi8>>, %yp: channel<tile<{y_tot_b}xi8>>,
    %tok_tx: channel<tile<64xi8>>, %tok_rx: channel<tile<64xi8>>,
    %y_buf: buffer, %y_base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %cytot = index.constant {y_tot_b} : index
  %c0_i = scalar.constant 0 : i32
  %c1536_i = scalar.constant 1536 : i32
  %c2048_i = scalar.constant 2048 : i32
  %cxrec_i = scalar.constant {x_rec_b} : i32
  %cymt_idx = index.constant {y_mt_b} : index
{chr(10).join(deq_consts)}
  %yw, %yv = channel.reserve %yc : channel<tile<{y_tot_b}xi8>> -> (write<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  scf.for %mt = [%c0 to %c16 step %c1] {{
    %y_idx = index.mul %mt, %cymt_idx : index
    %y_off_i = index.cast %y_idx : index to i32
{emit_nq_steps(True)}
  }}
{emit_sync(True, "end")}
  channel.publish %yw : write<tile<{y_tot_b}xi8>>
  %ry0, %vy0 = channel.acquire %yc : channel<tile<{y_tot_b}xi8>> -> (read<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  %oy0 = index.cast %y_base : index to offset
  %ey0 = buffer.view %y_buf[%oy0] : buffer -> view<{y_tot_b}xi8>
  %cpy0 = kernel.async.copy %vy0 to %ey0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{y_tot_b}xi8> to view<{y_tot_b}xi8> -> kernel.async.token
  %gy0 = kernel.async.group %cpy0 : kernel.async.token -> kernel.async.group
  kernel.async.wait %gy0 {{newer_groups = 0}} : kernel.async.group
  channel.release %ry0 : read<tile<{y_tot_b}xi8>>
  %yw1, %yv1 = channel.reserve %yc : channel<tile<{y_tot_b}xi8>> -> (write<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  %rn, %vn = channel.acquire %yp : channel<tile<{y_tot_b}xi8>> -> (read<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  low.invoke @copy_y(%ys_nbr, %ys) : (buffer, buffer)
  channel.release %rn : read<tile<{y_tot_b}xi8>>
  channel.publish %yw1 : write<tile<{y_tot_b}xi8>>
  %ry1, %vy1 = channel.acquire %yc : channel<tile<{y_tot_b}xi8>> -> (read<tile<{y_tot_b}xi8>>, view<{y_tot_b}xi8>)
  %yb1 = index.add %y_base, %cytot : index
  %oy1 = index.cast %yb1 : index to offset
  %ey1 = buffer.view %y_buf[%oy1] : buffer -> view<{y_tot_b}xi8>
  %cpy1 = kernel.async.copy %vy1 to %ey1 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{y_tot_b}xi8> to view<{y_tot_b}xi8> -> kernel.async.token
  %gy1 = kernel.async.group %cpy1 : kernel.async.token -> kernel.async.group
  kernel.async.wait %gy1 {{newer_groups = 0}} : kernel.async.group
  channel.release %ry1 : read<tile<{y_tot_b}xi8>>
  func.return
}}"""

    wl2_slots = 16
    xl2_slots = 8
    p = [
        f"pipeline.def<kernel> public retain target(@npu) @{func_name}() run(%x_a: buffer, %w_a: buffer, %y_a: buffer) {{",
        f"  %xu, %wu, %yu = buffer.assume.noalias %x_a, %w_a, %y_a : buffer, buffer, buffer",
        f"  %x, %w, %y = buffer.assume.alignment %xu, %wu, %yu {{minimum_alignment = 64}} : buffer, buffer, buffer",
        f"  %orig = index.constant 0 : offset",
        f"  %c1 = index.constant 1 : index",
        f"  %c2 = index.constant 2 : index",
        f"  %cxs = index.constant {x_slots} : index",
        f"  %cwl = index.constant {wl2_slots} : index",
        f"  %cxl = index.constant {xl2_slots} : index",
        f"  %c_64 = index.constant 64 : offset",
        f"  %c_wl2 = index.constant {wl2_slots * w_rec_b} : offset",
        f"  %c_xl2 = index.constant {xl2_slots * x_rec_b} : offset",
        f"  %c_ytot = index.constant {y_tot_b} : offset",
        f"  %c_xbuf = index.constant {x_slots * x_rec_b} : offset",
        f"  %c_wbuf = index.constant {2 * w_rec_b} : offset",
        f"  %c_wdeq = index.constant 4096 : offset",
    ]
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %c_wl2 : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%orig] : buffer -> view<{wl2_slots}x{w_rec_b}xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %cwl : view<{wl2_slots}x{w_rec_b}xi8>, index -> channel<tile<{w_rec_b}xi8>>")
    for r_idx in range(4):
        p.append(f"  %xl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %c_xl2 : buffer")
        p.append(f"  %xl2v_{r_idx} = buffer.view %xl2s_{r_idx}[%orig] : buffer -> view<{xl2_slots}x{x_rec_b}xi8>")
        p.append(f"  %xl2c_{r_idx} = channel.bind<fifo> %xl2v_{r_idx}, %cxl : view<{xl2_slots}x{x_rec_b}xi8>, index -> channel<tile<{x_rec_b}xi8>>")
    for col in range(8):
        for row in range(2, 6):
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            p.append(f"  %ys_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_ytot : buffer")
            p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x{y_tot_b}xi8>")
            p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x{y_tot_b}xi8>, index -> channel<tile<{y_tot_b}xi8>>")
            p.append(f"  %xs_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_xbuf : buffer")
            p.append(f"  %xv_{col}_{row} = buffer.view %xs_{col}_{row}[%orig] : buffer -> view<{x_slots}x{x_rec_b}xi8>")
            p.append(f"  %xc_{col}_{row} = channel.bind<fifo> %xv_{col}_{row}, %cxs : view<{x_slots}x{x_rec_b}xi8>, index -> channel<tile<{x_rec_b}xi8>>")
            p.append(f"  %ws_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_wbuf : buffer")
            p.append(f"  %wv_{col}_{row} = buffer.view %ws_{col}_{row}[%orig] : buffer -> view<2x{w_rec_b}xi8>")
            p.append(f"  %wc_{col}_{row} = channel.bind<fifo> %wv_{col}_{row}, %c2 : view<2x{w_rec_b}xi8>, index -> channel<tile<{w_rec_b}xi8>>")
            p.append(f"  %wdeq_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_wdeq : buffer")
            p.append(f"  %ts_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_64 : buffer")
            p.append(f"  %tv_{col}_{row} = buffer.view %ts_{col}_{row}[%orig] : buffer -> view<1x64xi8>")
            p.append(f"  %tc_{col}_{row} = channel.bind<fifo> %tv_{col}_{row}, %c1 : view<1x64xi8>, index -> channel<tile<64xi8>>")

    d8_x = ", ".join([f"channel<tile<{x_rec_b}xi8>>"] * 8)
    for r_idx in range(4):
        row = r_idx + 2
        p.append(f"  %xoff_{r_idx} = index.constant {r_idx * 8 * x_rec_b} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_x(%x, %xl2c_{r_idx}, %xoff_{r_idx}) : (buffer, channel<tile<{x_rec_b}xi8>>, index) }}")
        dsts = ", ".join([f"%xc_{c}_{row}" for c in range(8)])
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_x8(%xl2c_{r_idx}, {dsts}) : (channel<tile<{x_rec_b}xi8>>, {d8_x}) }}")

    d4_w = ", ".join([f"channel<tile<{w_rec_b}xi8>>"] * 4)
    for col in range(8):
        p.append(f"  %woff_{col} = index.constant {col * 128 * w_rec_b} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w(%w, %wl2c_{col}, %woff_{col}) : (buffer, channel<tile<{w_rec_b}xi8>>, index) }}")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fanout_w4(%wl2c_{col}, %wc_{col}_2, %wc_{col}_3, %wc_{col}_4, %wc_{col}_5) : (channel<tile<{w_rec_b}xi8>>, {d4_w}) }}")
        for pi, (re, ro) in enumerate([(2, 3), (4, 5)]):
            p.append(f"  %yoff_{col}_{pi} = index.constant {(col * 4 + pi * 2) * y_tot_b} : index")
            p.append(f"  pipeline.strand workers([{col}, {re}], [1, 1], [1, 1]) {{ func.call @worker_even(%xs_{col}_{re}, %ws_{col}_{re}, %wdeq_{col}_{re}, %wdeq_{col}_{ro}, %ys_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{re}, %wc_{col}_{re}, %yc_{col}_{re}, %yc_{col}_{ro}, %tc_{col}_{re}, %tc_{col}_{ro}, %y, %yoff_{col}_{pi}) : (buffer, buffer, buffer, buffer, buffer, buffer, channel<tile<{x_rec_b}xi8>>, channel<tile<{w_rec_b}xi8>>, channel<tile<{y_tot_b}xi8>>, channel<tile<{y_tot_b}xi8>>, channel<tile<64xi8>>, channel<tile<64xi8>>, buffer, index) }}")
            p.append(f"  pipeline.strand workers([{col}, {ro}], [1, 1], [1, 1]) {{ func.call @worker_odd(%xs_{col}_{ro}, %ws_{col}_{ro}, %wdeq_{col}_{ro}, %wdeq_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{ro}, %wc_{col}_{ro}, %yc_{col}_{ro}, %tc_{col}_{ro}, %tc_{col}_{re}) : (buffer, buffer, buffer, buffer, buffer, channel<tile<{x_rec_b}xi8>>, channel<tile<{w_rec_b}xi8>>, channel<tile<{y_tot_b}xi8>>, channel<tile<64xi8>>, channel<tile<64xi8>>) }}")

    p.append("}")
    hdr = "aie2p.target<array> @npu\naie2p.target<core> @core\n"
    return "\n".join([hdr, copy_y_fn, deq_fn, g_first, g_acc, g_last, ingress_x, fan_x, ingress_w, fan_w, worker_odd, worker_even, "\n".join(p)])


if __name__ == "__main__":
    M = int(sys.argv[1])
    out_p = sys.argv[2]
    srs_out = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    loom_p = out_p.replace(".xdna", ".loom")
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    with open(loom_p, "w") as f:
        f.write(gen_kernel(M, srs_out))
    t0 = time.time()
    r = subprocess.run([os.environ.get("LOOM_COMPILE", "loom-compile"), f"--target={TARGET}", loom_p, f"--output={out_p}"],
                       capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"COMPILE FAILED ({dt:.2f}s):\n{r.stderr[:2500]}")
        sys.exit(1)
    sz = os.path.getsize(out_p)
    print(f"Compiled {out_p} ({sz} B) in {dt:.2f} s!")
