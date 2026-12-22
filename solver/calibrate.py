"""Compile and run `hw_probe.c` to calibrate a pure `HardwareSpec`."""

from __future__ import annotations

import json
import statistics
import subprocess
import tempfile
from pathlib import Path

from solver.hardware import AmxSpec, CacheLevel, HardwareSpec, HostProfile, SyncSpec, TlbSpec

_PROBE_SRC = Path(__file__).resolve().parent / "hw_probe.c"


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals))


def calibrate_machine(
    out_path: Path | str | None = None,
    fork_warm_ns_override: float | None = None,
    samples: int = 1,
) -> HardwareSpec:
    """Build and execute `hw_probe.c` with native ISA flags and return a `HardwareSpec`."""
    n_runs = max(1, int(samples))
    raws: list[dict] = []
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
        for _ in range(n_runs):
            proc = subprocess.run(
                [str(bin_path)], check=True, capture_output=True, text=True
            )
            raws.append(json.loads(proc.stdout))

    raw = raws[0]
    cores = int(raw["cores"])
    ghz = _med([float(r["ghz"]) for r in raws])
    vec_regs = int(raw["vec_regs"])
    vec_bytes = int(raw["vec_bytes"])
    is_avx512 = bool(raw["has_avx512f"])

    amx_spec = None
    if bool(raw["has_amx_bf16"]):
        amx_raws = [r["amx"] for r in raws if r.get("amx") is not None]
        if amx_raws:
            amx_spec = AmxSpec(
                tdp_cycles=_med([float(a["tdp_cy"]) for a in amx_raws]),
                tile_load_bpc=_med([float(a["load_l1_bpc"]) for a in amx_raws]),
                tile_load_l2_bpc=_med([float(a["load_l2_bpc"]) for a in amx_raws]),
                tile_load_strided_bpc=_med([float(a["load_l2_strided_bpc"]) for a in amx_raws]),
                supports_bf16=True,
                supports_fp16=bool(raw["has_amx_fp16"]),
                store_narrow_cy=_med([float(a.get("store_narrow_cy", 0.0)) for a in amx_raws]),
                pack_b_cy_per_line=_med([float(a.get("pack_b_cy_per_line", 0.0)) for a in amx_raws]),
                allcore_ghz=_med([float(a.get("allcore_ghz", 0.0)) for a in amx_raws]),
            )
        else:
            amx_spec = AmxSpec(
                supports_bf16=True,
                supports_fp16=bool(raw["has_amx_fp16"]),
            )

    l1_raw = raw["l1"]
    l2_raw = raw["l2"]
    l3_raw = raw["l3"]
    cpuid_l3_bytes = int(l3_raw["bytes"])

    # Clamp private L1/L2 per-core bandwidth floor safely above read_sweep ILP limit.
    l1_bpc = max(_med([float(r["l1"]["bpc"]) for r in raws]), float(vec_bytes) * 2.0)
    l2_bpc_1t = max(
        _med([float(r["l2"]["bpc_1t"]) for r in raws]),
        _med([float(r["l2"]["bpc_all"]) for r in raws]) / max(1, cores),
    )
    l2_bpc_all = max(_med([float(r["l2"]["bpc_all"]) for r in raws]), l2_bpc_1t * float(cores))

    eff_l3_vals = [float(r["l3"].get("eff_bytes", r["l3"]["bytes"])) for r in raws]
    l3_cap_eff = int(min(float(cpuid_l3_bytes), _med(eff_l3_vals)))
    l3_retention = min(1.0, min(eff_l3_vals) / float(cpuid_l3_bytes)) if cpuid_l3_bytes > 0 else 1.0
    l3_bpc_1t = _med([float(r["l3"]["bpc_1t"]) for r in raws])
    l3_bpc_all = max(_med([float(r["l3"]["bpc_all"]) for r in raws]), l3_bpc_1t)

    dram_bpc_1t = _med([float(r["dram"]["bpc_1t"]) for r in raws])
    dram_bpc_all = max(_med([float(r["dram"]["bpc_all"]) for r in raws]), dram_bpc_1t)

    fork_cold = max(5000.0, _med([float(r["sync"]["fork_cold_ns"]) for r in raws]))
    raw_warm = [float(r["sync"]["fork_warm_ns"]) for r in raws]
    clean_warm = [w for w in raw_warm if w <= fork_cold]
    fork_warm_med = _med(clean_warm) if clean_warm else min(raw_warm)
    fork_warm = (
        float(fork_warm_ns_override)
        if fork_warm_ns_override is not None
        else max(250.0, min(fork_warm_med, fork_cold))
    )

    ghz_mins = [float(r.get("stability", {}).get("ghz_min", r["ghz"])) for r in raws]
    ghz_maxs = [float(r.get("stability", {}).get("ghz_max", r["ghz"])) for r in raws]
    ghz_spread_pct = (100.0 * (max(ghz_maxs) - min(ghz_mins)) / ghz) if ghz > 0.0 else 0.0

    def _hop_med(key: str) -> float:
        return _med([float(r.get("row_hop", {}).get(key, 0.0)) for r in raws])

    tile_eff_f32_vals = [float(r["tile_eff_f32"]) for r in raws if "tile_eff_f32" in r]
    host_profile = HostProfile(
        is_virtualized=bool(raw.get("is_virtualized", False)),
        cpu_vendor=str(raw.get("cpu_vendor", "")),
        cpu_signature=int(raw.get("cpu_signature", 0)),
        cpuid_l3_bytes=cpuid_l3_bytes,
        ghz_spread_pct=round(ghz_spread_pct, 2),
        l3_retention=round(l3_retention, 4),
    )

    spec = HardwareSpec(
        name=f"calibrated_{cores}c_{'avx512' if is_avx512 else 'avx2'}",
        cores=cores,
        ghz=ghz,
        vec_regs=vec_regs,
        vec_bytes=vec_bytes,
        fma_units=float(raw["fma_units"]),
        fma_latency=max(3.5, min(6.0, _med([float(r["fma_latency"]) for r in raws]))),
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
            knee_frac=_med([float(r["l1"].get("knee_frac", 0.0)) for r in raws]),
            shared_threads=max(1, int(l1_raw.get("shared_threads", 1))),
        ),
        l2=CacheLevel(
            name="L2",
            capacity_bytes=int(l2_raw["bytes"]),
            associativity=int(l2_raw["assoc"]),
            line_bytes=int(l2_raw["line"]),
            shared=False,
            bw_per_core_bpc=l2_bpc_1t,
            bw_agg_bpc=l2_bpc_all,
            latency_cycles=14.0 if is_avx512 else 12.0,
            write_allocate_factor=1.5,
            prefetch_streams=24 if is_avx512 else 16,
            knee_frac=_med([float(r["l2"].get("knee_frac", 0.0)) for r in raws]),
            shared_threads=max(1, int(l2_raw.get("shared_threads", 1))),
        ),
        l3=CacheLevel(
            name="L3",
            # Usable footprint measured at the L3 read rate.
            capacity_bytes=l3_cap_eff,
            associativity=int(l3_raw["assoc"]),
            line_bytes=int(l3_raw["line"]),
            shared=True,
            bw_per_core_bpc=l3_bpc_1t,
            bw_agg_bpc=l3_bpc_all,
            latency_cycles=55.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
            hop_cycles=_hop_med("l3_hop_cy"),
            hop_line_cycles=_hop_med("l3_line_cy"),
            hop_cycles_1t=_hop_med("l3_hop_1t_cy"),
            hop_line_cycles_1t=_hop_med("l3_line_1t_cy"),
        ),
        dram=CacheLevel(
            name="DRAM",
            capacity_bytes=64 * 1024 * 1024 * 1024,
            associativity=1,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=dram_bpc_1t,
            bw_agg_bpc=dram_bpc_all,
            latency_cycles=210.0,
            write_allocate_factor=2.0,
            prefetch_streams=12,
            hop_cycles=_hop_med("dram_hop_cy"),
            hop_line_cycles=_hop_med("dram_line_cy"),
            hop_cycles_1t=_hop_med("dram_hop_1t_cy"),
            hop_line_cycles_1t=_hop_med("dram_line_1t_cy"),
        ),
        tlb=TlbSpec(
            page_bytes=4096,
            l1_entries=64,
            l2_entries=1536,
            l1_miss_cycles=_med([float(r["tlb"]["l1_miss_cy"]) for r in raws]),
            l2_miss_cycles=_med([float(r["tlb"]["l2_miss_cy"]) for r in raws]),
        ),
        sync=SyncSpec(
            fork_warm_ns=fork_warm,
            fork_cold_ns=fork_cold,
            phase_barrier_ns=max(300.0, 0.75 * fork_warm),
            parallelize_ns=max(fork_warm, 6500.0),
        ),
        amx=amx_spec,
        tile_efficiency=max(0.5, min(1.0, _med([float(r.get("tile_eff", 1.0)) for r in raws]))),
        tile_efficiency_f32=(
            max(0.5, min(1.0, _med(tile_eff_f32_vals))) if tile_eff_f32_vals else 0.0
        ),
        tile_call_oh_cy=max(0.0, _med([float(r.get("tile_call_oh_cy", 0.0)) for r in raws])),
        coherency_handoff_bpc=max(
            0.0, _med([float(r.get("coherency", {}).get("handoff_bpc", 0.0)) for r in raws])
        ),
        host=host_profile,
    )
    if out_path is not None:
        spec.to_json(out_path)
    return spec
