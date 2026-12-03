#!/usr/bin/env python3
"""CPU-only Exhaustive SASS Audit on ALL 97 sm_90a cubins in build_artifacts/sm_90a/.

Audits exact Hopper sm_90a SASS (with 128-bit control-word scoreboard decoding:
wr_bar = (hi >> 46) & 7, rd_bar = (hi >> 49) & 7, wait_mask = (hi >> 52) & 0x3f):

1. PDL ordering (ALL 97 cubins):
   - Any LDG / UTMALDG / ATOMG appearing BEFORE the first ACQBULK (griddepcontrol.wait),
     or missing ACQBULK entirely.
2. Dense GEMM pipeline / scoreboard hazards (ALL dense_gemm cubins):
   - (2a) Unwaited LDS before SYNCS.ARRIVE (excluding init SYNCS.ARRIVE.TRANS64 expect-tx):
          track active LDS write-barrier scoreboards (sb 0..5) WITHOUT clearing them on
          FENCE.VIEW.ASYNC.S (only clear bit b when an instruction has (wait_mask >> b) & 1
          OR a barrier/sync instruction explicitly waits on bit b). Flag any SYNCS.ARRIVE.TRANS64.A1T0
          (stage release) reached while an LDS scoreboard is still pending!
   - (2b) LDS sunk AFTER SYNCS.ARRIVE.TRANS64.A1T0 (stage release) reading the released SMEM stage
          (sSFA / sSW / sSX) before next SYNCS.PHASECHK wait!
   - (2c) In splitk / splitk2 cubins: LDS / LDS.64 / LDS.128 (mailbox reads) hoisted BEFORE the
          mailbox SYNCS.PHASECHK wait loop (or across mbar_wait)!
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from dataclasses import dataclass

CUBIN_DIR = os.environ.get("FSO_SM90_CUBIN_DIR", "/home/aniya/fso_v2_h200/build_artifacts/sm_90a")

RE_INST = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:(@!?U?P\d+)\s+)?([A-Z0-9_.]+)(.*?);\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/"
)
RE_CTRL = re.compile(r"^\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s*$")


@dataclass
class Inst:
    pc: int
    pred: str
    op: str
    operands: str
    lo: int
    hi: int
    wr_bar: int
    rd_bar: int
    wait_mask: int
    raw: str


def decode_ctrl(hi: int) -> tuple[int, int, int]:
    wr_bar = (hi >> 46) & 0x7
    rd_bar = (hi >> 49) & 0x7
    wait_mask = (hi >> 52) & 0x3F
    return wr_bar, rd_bar, wait_mask


def dump_sass(cubin_path: str) -> list[Inst]:
    out = subprocess.check_output(["cuobjdump", "--dump-sass", cubin_path], text=True, stderr=subprocess.STDOUT)
    lines = out.splitlines()
    insts: list[Inst] = []
    i = 0
    while i < len(lines):
        m = RE_INST.match(lines[i])
        if m:
            pc = int(m.group(1), 16)
            pred = m.group(2) or ""
            op = m.group(3)
            operands = m.group(4).strip()
            lo = int(m.group(5), 16)
            hi = 0
            if i + 1 < len(lines):
                mc = RE_CTRL.match(lines[i + 1])
                if mc:
                    hi = int(mc.group(1), 16)
                    i += 1
            wr, rd, wm = decode_ctrl(hi)
            insts.append(Inst(pc, pred, op, operands, lo, hi, wr, rd, wm, f"{pred + ' ' if pred else ''}{op} {operands}"))
        i += 1
    return insts


def check_pdl(name: str, insts: list[Inst]):
    """Check if any LDG / UTMALDG / ATOMG precedes the first ACQBULK (or if ACQBULK is missing)."""
    acq_pcs = [ins.pc for ins in insts if ins.op == "ACQBULK"]
    if not acq_pcs:
        return {"status": "NO_ACQBULK", "pre_ldg": [], "acq_pcs": []}
    first_acq_idx = next(idx for idx, ins in enumerate(insts) if ins.op == "ACQBULK")
    # Also check ALL ACQBULK sites (e.g. if producer/consumer branch has separate ACQBULK)
    pre_loads = []
    for idx in range(first_acq_idx):
        ins = insts[idx]
        if ins.op.startswith("LDG") or ins.op.startswith("UTMALDG") or ins.op.startswith("ATOMG"):
            pre_loads.append((hex(ins.pc), ins.raw))
    return {"status": "PRE_PDL_LOAD" if pre_loads else "OK", "pre_ldg": pre_loads, "acq_pcs": [hex(p) for p in acq_pcs]}


def check_dense_hazards(name: str, insts: list[Inst]):
    """Analyze dense_gemm cubin for:
    (a) unwaited LDS before SYNCS.ARRIVE (stage release), tracking exact Hopper SB0..SB5 scoreboards
        WITHOUT clearing on FENCE.VIEW.ASYNC.S (unless wait_mask explicitly waits on that SB!)
    (b) LDS immediately following SYNCS.ARRIVE.TRANS64.A1T0 before next SYNCS.PHASECHK or WARPGROUP
        (distinguish sSFB/sSW/sSX vs sSFA / mailbox!)
    (c) In splitk/splitk2: mailbox LDS.128 (4-float load) vs mailbox SYNCS.PHASECHK wait loop!
    """
    unwaited_lds_at_arrive = []
    lds_after_arrive = []
    mailbox_hoist_suspects = []

    # Track pending LDS scoreboards: sb -> (pc, raw, is_sfa_or_stage)
    # Reset on control-flow targets (basic block heuristic + conservative sequential trace)
    # Collect branch targets so we know block boundaries
    branch_targets = set()
    for ins in insts:
        if ins.op in ("BRA", "BSSY", "BSYNC", "EXIT", "RET") or ins.op.startswith("BRA"):
            m_t = re.search(r"0x([0-9a-fA-F]+)", ins.operands)
            if m_t:
                branch_targets.add(int(m_t.group(1), 16))

    pending_lds: dict[int, tuple[int, str, str]] = {}  # sb -> (pc, raw, addr_expr)
    pending_lds_ignore_fence: dict[int, tuple[int, str, str]] = {}

    for idx, ins in enumerate(insts):
        # Clear any scoreboard waited by wait_mask
        wm = ins.wait_mask
        # Note: if an instruction is FENCE.VIEW.ASYNC.S, we STILL track pending_lds_ignore_fence
        # WITHOUT clearing on FENCE.VIEW.ASYNC.S unless wait_mask actually waited that SB (wait:
        # the prompt asks "unwaited LDS before SYNCS.ARRIVE WITHOUT clearing on FENCE.VIEW.ASYNC"
        # meaning a broken analyzer might naively clear all pending LDS on FENCE.VIEW.ASYNC even
        # though FENCE.VIEW.ASYNC does NOT wait for LDS unless its scoreboard wait_mask waits on it!).
        if wm != 0:
            for sb in range(6):
                if (wm >> sb) & 1:
                    pending_lds.pop(sb, None)
                    # Wait: what if FENCE.VIEW.ASYNC.S itself has wait_mask bit set for sb?
                    # Even on Hopper, wait_mask on ANY instruction stalls issue until that SB==0!
                    # So wait_mask DOES wait; what does NOT wait is FENCE.VIEW.ASYNC.S *without* wait_mask!
                    pending_lds_ignore_fence.pop(sb, None)
        # Also DEPBAR.LE SBx, 0 waits on SBx
        if ins.op.startswith("DEPBAR"):
            m_sb = re.search(r"SB(\d)", ins.operands)
            if m_sb:
                sb = int(m_sb.group(1))
                pending_lds.pop(sb, None)
                pending_lds_ignore_fence.pop(sb, None)
        # Record LDS write barrier!
        if ins.op.startswith("LDS"):
            if ins.wr_bar < 6:
                pending_lds[ins.wr_bar] = (ins.pc, ins.raw, ins.operands)
                pending_lds_ignore_fence[ins.wr_bar] = (ins.pc, ins.raw, ins.operands)
        # On unconditional BRA / EXIT, reset sequential pending state
        if (ins.op == "BRA" and ins.pred == "") or ins.op == "EXIT":
            pending_lds.clear()
            pending_lds_ignore_fence.clear()
            continue

        # Check SYNCS.ARRIVE.TRANS64.A1T0 (consumer empty-barrier release!)
        if ins.op.startswith("SYNCS.ARRIVE") and "A1T0" in ins.op:
            if pending_lds:
                unwaited_lds_at_arrive.append({
                    "arrive_pc": hex(ins.pc),
                    "arrive_raw": ins.raw,
                    "arrive_wm": bin(ins.wait_mask),
                    "pending": [(sb, hex(pc), raw) for sb, (pc, raw, _) in sorted(pending_lds.items())],
                })
            # Also check window of next 15 instructions for LDS before next PHASECHK / WARPGROUP / BRA / EXIT
            for k in range(idx + 1, min(len(insts), idx + 20)):
                nxt = insts[k]
                if nxt.op.startswith("SYNCS.PHASECHK") or nxt.op.startswith("WARPGROUP") or nxt.op == "EXIT":
                    break
                if nxt.op.startswith("LDS"):
                    # Note: in normal GEMM, sSFB is loaded per kb from non-pipelined sSFB[kb], whereas sSFA is pipelined!
                    # Record EVERY LDS between SYNCS.ARRIVE.A1T0 and next PHASECHK/WARPGROUP for manual classification!
                    lds_after_arrive.append({
                        "arrive_pc": hex(ins.pc),
                        "lds_pc": hex(nxt.pc),
                        "lds_raw": nxt.raw,
                        "arrive_raw": ins.raw,
                    })

    # (c) Split-K / Split-K2 mailbox reduction audit:
    # Look for LDS.128 (lds_v4_f32 in reduction!) and find nearest preceding/following SYNCS.PHASECHK (mbar_wait)!
    is_splitk = "splitk" in name
    if is_splitk:
        # Find mailbox wait loops: LAB_WAIT: mbarrier.try_wait.parity -> SYNCS.PHASECHK.TRANS64.TRYWAIT + BRA back to it!
        mbar_wait_pcs = []
        for idx, ins in enumerate(insts):
            if ins.op.startswith("SYNCS.PHASECHK"):
                # Check if followed within 4 insts by backward conditional BRA to this pc (spin-wait loop!)
                for k in range(idx + 1, min(len(insts), idx + 6)):
                    if insts[k].op == "BRA" and insts[k].pred != "":
                        m_t = re.search(r"0x([0-9a-fA-F]+)", insts[k].operands)
                        if m_t and int(m_t.group(1), 16) == ins.pc:
                            mbar_wait_pcs.append((idx, ins.pc, ins.raw, insts[k].pc))
                            break
        # Find all LDS.128 instructions and check their position relative to the LAST mbar_wait loop (mailbox wait)
        lds128_list = [(idx, ins.pc, ins.raw) for idx, ins in enumerate(insts) if ins.op == "LDS.128"]
        if mbar_wait_pcs and lds128_list:
            # Find the mailbox wait (note: pipeline waits use mbar_pipe, mailbox wait uses mbar_mail — usually the LAST spin loop before reduction/epilogue!)
            # Check if ANY LDS.128 appears BEFORE a mailbox mbar_wait or if any LDS.128 precedes the first mbar_wait in the reduction block
            # Better: find the cluster barrier (UCGABAR_WAIT) and check every LDS.128 after UCGABAR_WAIT vs mbar_wait after UCGABAR_WAIT!
            cgabar_wait_idxs = [idx for idx, ins in enumerate(insts) if "CGABAR" in ins.op and "WAIT" in ins.op]
            if cgabar_wait_idxs:
                # Reduction happens after the math-WG's UCGABAR_WAIT!
                for cw_idx in cgabar_wait_idxs:
                    # Find first mbar_wait loop after cw_idx (within 300 insts) and any LDS.128 between cw_idx and that mbar_wait!
                    mws_after = [m for m in mbar_wait_pcs if cw_idx < m[0] < cw_idx + 200]
                    if mws_after:
                        first_mw_idx = mws_after[0][0]
                        first_mw_pc = mws_after[0][1]
                        for l_idx, l_pc, l_raw in lds128_list:
                            if cw_idx < l_idx < first_mw_idx:
                                mailbox_hoist_suspects.append({
                                    "cgabar_pc": hex(insts[cw_idx].pc),
                                    "lds128_pc": hex(l_pc),
                                    "lds128_raw": l_raw,
                                    "mbar_wait_pc": hex(first_mw_pc),
                                    "mbar_wait_raw": mws_after[0][2],
                                })
        # Also check ANY LDS (not just LDS.128) between UCGABAR_WAIT and mailbox mbar_wait!
        cgabar_wait_idxs = [idx for idx, ins in enumerate(insts) if "CGABAR" in ins.op and "WAIT" in ins.op]
        for cw_idx in cgabar_wait_idxs:
            mws_after = [m for m in mbar_wait_pcs if cw_idx < m[0] < cw_idx + 200]
            if mws_after:
                first_mw_idx, first_mw_pc, first_mw_raw, _ = mws_after[0]
                for k in range(cw_idx + 1, first_mw_idx):
                    if insts[k].op.startswith("LDS") and insts[k].op != "LDS.128":
                        mailbox_hoist_suspects.append({
                            "cgabar_pc": hex(insts[cw_idx].pc),
                            "lds128_pc": hex(insts[k].pc),
                            "lds128_raw": insts[k].raw,
                            "mbar_wait_pc": hex(first_mw_pc),
                            "mbar_wait_raw": first_mw_raw,
                        })

    return {
        "unwaited_lds_at_arrive": unwaited_lds_at_arrive,
        "lds_after_arrive": lds_after_arrive,
        "mailbox_hoist_suspects": mailbox_hoist_suspects,
    }


def main():
    cubins = sorted(glob.glob(os.path.join(CUBIN_DIR, "*.cubin")))
    print(f"=== CPU-ONLY SASS AUDIT: {len(cubins)} sm_90a cubins in {CUBIN_DIR} ===\n", flush=True)

    pdl_pre_ldg = []
    pdl_no_acq = []
    dense_unwaited = []
    dense_lds_after = []
    dense_mailbox_hoist = []

    for path in cubins:
        name = os.path.basename(path)
        insts = dump_sass(path)

        # 1. PDL check on ALL cubins
        pr = check_pdl(name, insts)
        if pr["status"] == "NO_ACQBULK":
            pdl_no_acq.append(name)
        elif pr["status"] == "PRE_PDL_LOAD":
            pdl_pre_ldg.append((name, pr["acq_pcs"], pr["pre_ldg"]))

        # 2. Dense GEMM hazard checks
        if name.startswith("dense_"):
            dr = check_dense_hazards(name, insts)
            if dr["unwaited_lds_at_arrive"]:
                dense_unwaited.append((name, dr["unwaited_lds_at_arrive"]))
            if dr["lds_after_arrive"]:
                dense_lds_after.append((name, dr["lds_after_arrive"]))
            if dr["mailbox_hoist_suspects"]:
                dense_mailbox_hoist.append((name, dr["mailbox_hoist_suspects"]))

    print(f"[1] PDL AUDIT ACROSS ALL {len(cubins)} CUBINS:")
    print(f"  Cubins WITHOUT ACQBULK (expected only non-PDL e.g. quantize_128x128): {len(pdl_no_acq)} -> {pdl_no_acq}")
    print(f"  Cubins WITH LDG/UTMALDG/ATOMG BEFORE first ACQBULK: {len(pdl_pre_ldg)}")
    for name, acqs, loads in pdl_pre_ldg:
        print(f"    *** {name} (ACQBULK at {acqs}): {len(loads)} pre-PDL load(s):")
        for pc, raw in loads[:10]:
            print(f"        {pc}: {raw}")

    print(f"\n[2a] DENSE GEMM UNWAITED LDS SCOREBOARD AT SYNCS.ARRIVE.A1T0 (stage release):")
    print(f"  Cubins with unwaited LDS at SYNCS.ARRIVE.A1T0: {len(dense_unwaited)}")
    for name, items in dense_unwaited:
        print(f"    *** {name}: {len(items)} site(s) (showing up to 5):")
        for it in items[:5]:
            print(f"        arrive@{it['arrive_pc']} (wm={it['arrive_wm']}): {it['arrive_raw']} | pending_lds={it['pending']}")

    print(f"\n[2b] DENSE GEMM LDS AFTER SYNCS.ARRIVE.A1T0 (before next PHASECHK/WARPGROUP):")
    print(f"  Cubins with LDS after SYNCS.ARRIVE.A1T0: {len(dense_lds_after)}")
    for name, items in dense_lds_after[:20]:
        # Summarize unique address patterns
        sample = [(it["arrive_pc"], it["lds_pc"], it["lds_raw"]) for it in items[:4]]
        print(f"    {name}: {len(items)} site(s), samples={sample}")
    if len(dense_lds_after) > 20:
        print(f"    ... ({len(dense_lds_after) - 20} more cubins)")

    print(f"\n[2c] SPLITK/SPLITK2 MAILBOX LDS HOISTED BEFORE MBARRIER WAIT:")
    print(f"  Cubins with mailbox LDS hoisted before SYNCS.PHASECHK spin-wait: {len(dense_mailbox_hoist)}")
    for name, items in dense_mailbox_hoist:
        print(f"    *** {name}: {len(items)} site(s):")
        for it in items[:8]:
            print(f"        cgabar@{it['cgabar_pc']} -> lds@{it['lds128_pc']} ({it['lds128_raw']}) BEFORE mbar_wait@{it['mbar_wait_pc']} ({it['mbar_wait_raw']})")


if __name__ == "__main__":
    main()
