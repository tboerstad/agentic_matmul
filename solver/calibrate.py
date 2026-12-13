"""Compile and run `hw_probe.c` to calibrate a pure `HardwareSpec`."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from solver.hardware import AmxSpec, CacheLevel, HardwareSpec, SyncSpec, TlbSpec

_PROBE_SRC = Path(__file__).resolve().parent / "hw_probe.c"


def calibrate_machine(
    out_path: Path | str | None = None,
    fork_warm_ns_override: float | None = None,
) -> HardwareSpec:
    """Build and execute `hw_probe.c` with native ISA flags and return a `HardwareSpec`."""
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "hw_probe"
        compile_cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-pthread",
            str(_PROBE_SRC),
            "-lm",
            "-o",
            str(bin_path),
        ]
        subprocess.run(compile_cmd, check=True, capture_output=True, text=True)
        proc = subprocess.run(
            [str(bin_path)], check=True, capture_output=True, text=True
        )
    raw = json.loads(proc.stdout)

    cores = int(raw["cores"])
    ghz = float(raw["ghz"])
    vec_regs = int(raw["vec_regs"])
    vec_bytes = int(raw["vec_bytes"])
    is_avx512 = bool(raw["has_avx512f"])

    amx_spec = None
    if bool(raw["has_amx_bf16"]):
        amx_raw = raw.get("amx")
        if amx_raw is not None:
            # Measured on this machine: tdp cost and the cycles tile loads add.
            amx_spec = AmxSpec(
                tdp_cycles=float(amx_raw["tdp_cy"]),
                tile_load_bpc=float(amx_raw["load_l1_bpc"]),
                tile_load_l2_bpc=float(amx_raw["load_l2_bpc"]),
                tile_load_strided_bpc=float(amx_raw["load_l2_strided_bpc"]),
                supports_bf16=True,
                supports_fp16=bool(raw["has_amx_fp16"]),
                store_narrow_cy=float(amx_raw.get("store_narrow_cy", 0.0)),
                pack_b_cy_per_line=float(amx_raw.get("pack_b_cy_per_line", 0.0)),
            )
        else:
            amx_spec = AmxSpec(
                supports_bf16=True,
                supports_fp16=bool(raw["has_amx_fp16"]),
            )

    l1_raw = raw["l1"]
    l2_raw = raw["l2"]
    l3_raw = raw["l3"]
    dram_raw = raw["dram"]
    hop_raw = raw.get("row_hop", {})
    coherency_raw = raw.get("coherency", {})
    tlb_raw = raw["tlb"]
    sync_raw = raw["sync"]

    # Clamp private L1/L2 per-core bandwidth floor safely above read_sweep ILP limit.
    l1_bpc = max(float(l1_raw["bpc"]), float(vec_bytes) * 2.0)
    l2_bpc_1t = max(float(l2_raw["bpc_1t"]), float(l2_raw["bpc_all"]) / max(1, cores))
    fork_warm = (
        float(fork_warm_ns_override)
        if fork_warm_ns_override is not None
        else max(250.0, float(sync_raw["fork_warm_ns"]))
    )

    spec = HardwareSpec(
        name=f"calibrated_{cores}c_{'avx512' if is_avx512 else 'avx2'}",
        cores=cores,
        ghz=ghz,
        vec_regs=vec_regs,
        vec_bytes=vec_bytes,
        fma_units=float(raw["fma_units"]),
        fma_latency=max(3.5, min(6.0, float(raw["fma_latency"]))),
        load_ports=3.0 if is_avx512 else 2.0,
        store_ports=2.0 if is_avx512 else 1.0,
        half_vec_fma_cost=0.5 if is_avx512 else 1.0,
        widen_scalar_alu_cost=1.0,
        widen_vec_alu_cost=0.5,
        has_avx512_fp16=bool(raw["has_avx512_fp16"]),
        l1=CacheLevel(
            name="L1",
            capacity_bytes=int(l1_raw["bytes"]),
            associativity=int(l1_raw["assoc"]),
            line_bytes=int(l1_raw["line"]),
            shared=False,
            bw_per_core_bpc=l1_bpc,
            bw_agg_bpc=l1_bpc * float(cores),
            latency_cycles=5.0 if is_avx512 else 4.0,
            write_allocate_factor=1.5,
            prefetch_streams=24 if is_avx512 else 16,
            knee_frac=float(l1_raw.get("knee_frac", 0.0)),
        ),
        l2=CacheLevel(
            name="L2",
            capacity_bytes=int(l2_raw["bytes"]),
            associativity=int(l2_raw["assoc"]),
            line_bytes=int(l2_raw["line"]),
            shared=False,
            bw_per_core_bpc=l2_bpc_1t,
            bw_agg_bpc=max(float(l2_raw["bpc_all"]), l2_bpc_1t * float(cores)),
            latency_cycles=14.0 if is_avx512 else 12.0,
            write_allocate_factor=1.5,
            prefetch_streams=24 if is_avx512 else 16,
            knee_frac=float(l2_raw.get("knee_frac", 0.0)),
        ),
        l3=CacheLevel(
            name="L3",
            # The footprint the probe saw stay at the L3 read rate. On a
            # shared host this is well below the cpuid size.
            capacity_bytes=int(min(float(l3_raw["bytes"]), float(l3_raw.get("eff_bytes", l3_raw["bytes"])))),
            associativity=int(l3_raw["assoc"]),
            line_bytes=int(l3_raw["line"]),
            shared=True,
            bw_per_core_bpc=float(l3_raw["bpc_1t"]),
            bw_agg_bpc=max(float(l3_raw["bpc_all"]), float(l3_raw["bpc_1t"])),
            latency_cycles=55.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
            hop_cycles=float(hop_raw.get("l3_hop_cy", 0.0)),
            hop_line_cycles=float(hop_raw.get("l3_line_cy", 0.0)),
            hop_cycles_1t=float(hop_raw.get("l3_hop_1t_cy", 0.0)),
            hop_line_cycles_1t=float(hop_raw.get("l3_line_1t_cy", 0.0)),
        ),
        dram=CacheLevel(
            name="DRAM",
            capacity_bytes=64 * 1024 * 1024 * 1024,
            associativity=1,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=float(dram_raw["bpc_1t"]),
            bw_agg_bpc=max(float(dram_raw["bpc_all"]), float(dram_raw["bpc_1t"])),
            latency_cycles=210.0,
            write_allocate_factor=2.0,
            prefetch_streams=12,
            hop_cycles=float(hop_raw.get("dram_hop_cy", 0.0)),
            hop_line_cycles=float(hop_raw.get("dram_line_cy", 0.0)),
            hop_cycles_1t=float(hop_raw.get("dram_hop_1t_cy", 0.0)),
            hop_line_cycles_1t=float(hop_raw.get("dram_line_1t_cy", 0.0)),
        ),
        tlb=TlbSpec(
            page_bytes=4096,
            l1_entries=64,
            l2_entries=1536,
            l1_miss_cycles=float(tlb_raw["l1_miss_cy"]),
            l2_miss_cycles=float(tlb_raw["l2_miss_cy"]),
        ),
        sync=SyncSpec(
            fork_warm_ns=fork_warm,
            fork_cold_ns=max(5000.0, float(sync_raw["fork_cold_ns"])),
            phase_barrier_ns=max(300.0, 0.75 * fork_warm),
            parallelize_ns=max(fork_warm, 6500.0),
        ),
        amx=amx_spec,
        tile_efficiency=max(0.5, min(1.0, float(raw.get("tile_eff", 1.0)))),
        tile_efficiency_f32=max(0.5, min(1.0, float(raw["tile_eff_f32"]))) if "tile_eff_f32" in raw else 0.0,
        tile_call_oh_cy=max(0.0, float(raw.get("tile_call_oh_cy", 0.0))),
        coherency_handoff_bpc=max(0.0, float(coherency_raw.get("handoff_bpc", 0.0))),
    )
    if out_path is not None:
        spec.to_json(out_path)
    return spec
