"""Pure, kernel-independent architectural hardware specification.

Every parameter here describes an observable property of the CPU, ISA, cache
hierarchy, TLB, or thread runtime. None of the numbers are fitted to GEMM
execution times or existing micro-kernels, and transient multi-tenant VM
artifacts (straggle, stolen cache capacity) are excluded so optimization targets
true architectural Speed of Light (SOL).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Optional


class DType(str, Enum):
    F64 = "f64"
    F32 = "f32"
    BF16 = "bf16"
    F16 = "f16"

    @property
    def bytes(self) -> int:
        if self is DType.F64:
            return 8
        if self is DType.F32:
            return 4
        return 2


@dataclass(frozen=True)
class CacheLevel:
    """One level of the memory hierarchy."""

    name: str
    capacity_bytes: int
    associativity: int
    line_bytes: int
    shared: bool
    bw_per_core_bpc: float  # bytes per core cycle for one active core
    bw_agg_bpc: float  # aggregate bytes per core cycle across all cores
    latency_cycles: float
    write_allocate_factor: float = 2.0
    prefetch_streams: int = 16
    # Cost of a short read that lands on a new page of this level's data
    # (one row hop of an in-place or strip-packed operand), as
    # hop_cycles + lines * hop_line_cycles, measured per core with every core
    # hopping. The `_1t` pair is the same fit with one core hopping alone.
    # Zero when the machine has no row-hop calibration; the model then uses
    # its stream-rate terms.
    hop_cycles: float = 0.0
    hop_line_cycles: float = 0.0
    hop_cycles_1t: float = 0.0
    hop_line_cycles_1t: float = 0.0
    # Calibrated capacity knee fraction where misses begin (0.0 = use associativity default).
    knee_frac: float = 0.0
    # Number of logical CPUs sharing this private cache instance (e.g. 2 for SMT).
    shared_threads: int = 1

    def effective_bw_bpc(self, active_cores: int) -> float:
        """Per-worker effective bandwidth in bytes per core cycle."""
        n = max(1, active_cores)
        if not self.shared:
            return self.bw_per_core_bpc
        return min(self.bw_per_core_bpc, self.bw_agg_bpc / float(n))

    def effective_capacity_bytes(self, active_cores: int, total_cores: int) -> int:
        """Per-worker share of this cache instance when SMT threads share it."""
        if self.shared_threads <= 1 or self.shared or active_cores <= 1:
            return self.capacity_bytes
        tot = max(1, total_cores)
        per_cluster = min(
            self.shared_threads,
            max(1, (active_cores * self.shared_threads + tot - 1) // tot),
        )
        return max(self.line_bytes, self.capacity_bytes // per_cluster)

    @property
    def num_sets(self) -> int:
        if self.capacity_bytes <= 0 or self.associativity <= 0 or self.line_bytes <= 0:
            return 1
        return max(1, self.capacity_bytes // (self.associativity * self.line_bytes))


@dataclass(frozen=True)
class TlbSpec:
    """Data TLB geometry and miss penalties in core clock cycles."""

    page_bytes: int = 4096
    l1_entries: int = 64
    l2_entries: int = 1536
    l1_miss_cycles: float = 7.0
    l2_miss_cycles: float = 40.0


@dataclass(frozen=True)
class AmxSpec:
    """Intel AMX tile unit parameters."""

    tile_regs: int = 8
    tile_m: int = 16
    tile_n: int = 16
    tile_k_bytes: int = 64  # 32 bf16 or f16 elements
    tdp_cycles: float = 16.0  # cycles per tdpbf16ps / tdpfp16ps instruction
    # Tile loads do not overlap with the dot products: a K step costs its tdp
    # cycles plus its loaded bytes divided by these rates.
    tile_load_bpc: float = 84.0  # tile loads from L1, bytes per added cycle
    tile_load_l2_bpc: float = 44.0  # tile loads from L2, bytes per added cycle
    # Tile loads whose sixteen rows sit a page or more apart (A read in
    # place). 0 means unmeasured: the contiguous L2 rate is used.
    tile_load_strided_bpc: float = 0.0
    tile_cfg_cycles: float = 200.0  # ldtilecfg + tilerelease per worker call
    split_line_factor: float = 1.7  # slowdown factor when strided tileloadd splits 64B lines
    supports_bf16: bool = True
    supports_fp16: bool = True
    # Measured cycles per 32x32 tile store+narrow and per 64B line VNNI B-pack (0 = derive from core widths).
    store_narrow_cy: float = 0.0
    pack_b_cy_per_line: float = 0.0
    # Sustained all-core AMX clock in GHz (0 falls back to hw.ghz).
    allcore_ghz: float = 0.0

    @property
    def k_elems(self) -> int:
        return self.tile_k_bytes // 2


@dataclass(frozen=True)
class SyncSpec:
    """Parallel region synchronization costs in nanoseconds."""

    fork_warm_ns: float = 2000.0
    fork_cold_ns: float = 35000.0
    phase_barrier_ns: float = 1500.0
    parallelize_ns: float = 0.0


@dataclass(frozen=True)
class HostProfile:
    """Static CPU identity and observed host stability telemetry."""

    is_virtualized: bool = False
    cpu_vendor: str = ""
    cpu_signature: int = 0
    cpuid_l3_bytes: int = 0
    ghz_spread_pct: float = 0.0
    l3_retention: float = 1.0


@dataclass(frozen=True)
class HardwareSpec:
    """Complete architectural machine specification."""

    name: str
    cores: int
    ghz: float
    vec_regs: int
    vec_bytes: int
    fma_units: float
    fma_latency: float
    load_ports: float
    store_ports: float
    half_vec_fma_cost: float
    widen_scalar_alu_cost: float
    widen_vec_alu_cost: float
    has_avx512_fp16: bool
    l1: CacheLevel
    l2: CacheLevel
    l3: CacheLevel
    dram: CacheLevel
    tlb: TlbSpec
    sync: SyncSpec
    amx: Optional[AmxSpec] = None
    # FMA rate a real register tile reaches, as a fraction of the bare FMA
    # chains the clock is measured with. The tile also issues its B loads, A
    # broadcasts and loop uops every K step. 1.0 when not calibrated.
    tile_efficiency: float = 1.0
    tile_efficiency_f32: float = 0.0
    tile_call_oh_cy: float = 0.0
    # Cross-core Modified->Shared cache-line handoff rate in bytes per cycle per reader.
    coherency_handoff_bpc: float = 0.0
    host: HostProfile = HostProfile()

    @property
    def is_noisy_host(self) -> bool:
        """True when running under a hypervisor or exhibiting significant clock or L3 drift."""
        return (
            self.host.is_virtualized
            or self.host.ghz_spread_pct >= 5.0
            or self.host.l3_retention < 0.80
        )

    def fingerprint(self) -> str:
        """Deterministic static microarchitecture key for WisdomCache isolation."""
        isa = "avx512" if self.vec_bytes >= 64 else "avx2"
        if self.amx is not None:
            amx_tag = "amx16" if self.amx.supports_fp16 else "amx"
        else:
            amx_tag = "noamx"
        env_tag = "vm" if self.host.is_virtualized else "bm"
        l1k = self.l1.capacity_bytes // 1024
        l2k = self.l2.capacity_bytes // 1024
        if self.host.cpu_signature != 0:
            vendor = self.host.cpu_vendor or "x86"
            prefix = f"{vendor}_{self.host.cpu_signature:x}"
        else:
            prefix = self.name
        return f"{prefix}_{self.cores}c_{isa}_{amx_tag}_l1k{l1k}_l2k{l2k}_{env_tag}"

    def lanes(self, dtype: DType) -> int:
        return self.vec_bytes // dtype.bytes

    def supports_half_vec(self, compute_dtype: DType) -> bool:
        """True when mixed full+half-vector tiles avoid full-rate FMA penalties."""
        return self.half_vec_fma_cost < 1.0 and self.lanes(compute_dtype) >= 8

    def effective_ghz(self, engine: str, active_cores: int) -> float:
        """Effective sustained clock in GHz for the active engine and core count."""
        if engine == "amx" and self.amx is not None and self.amx.allcore_ghz > 0.0 and active_cores > 1:
            return min(self.ghz, self.amx.allcore_ghz)
        return self.ghz

    def tile_efficiency_for(self, compute_dtype: DType) -> float:
        """Measured register-tile FMA efficiency for `compute_dtype`."""
        if compute_dtype == DType.F32 and self.tile_efficiency_f32 > 0.0:
            return self.tile_efficiency_f32
        return self.tile_efficiency

    def achievable_efficiency(self, engine: str, compute_dtype: DType) -> float:
        """Achievable fraction of peak compute throughput for `(engine, compute_dtype)`."""
        if engine == "amx" and self.amx is not None:
            return self.amx.tdp_cycles / (
                self.amx.tdp_cycles + 1024.0 / max(1.0, self.amx.tile_load_bpc)
            )
        return max(0.5, min(1.0, self.tile_efficiency_for(compute_dtype)))

    def effective_handoff_bpc(self, active_cores: int) -> float:
        """Effective per-reader transfer rate for cross-core Modified->Shared data."""
        if self.coherency_handoff_bpc > 0.0:
            return self.coherency_handoff_bpc
        base = min(self.l2.bw_per_core_bpc, self.l3.effective_bw_bpc(max(2, active_cores)))
        return max(1.0, 0.45 * base)

    def peak_flops_per_cycle_per_core(
        self, compute_dtype: DType, engine: str = "simd"
    ) -> float:
        if engine == "amx":
            if self.amx is None:
                return 0.0
            flops_per_tile_op = (
                2.0 * self.amx.tile_m * self.amx.tile_n * self.amx.k_elems
            )
            return flops_per_tile_op / self.amx.tdp_cycles
        return float(self.lanes(compute_dtype)) * 2.0 * self.fma_units

    def peak_gflops(self, compute_dtype: DType, engine: str = "simd") -> float:
        return (
            float(self.cores)
            * self.ghz
            * self.peak_flops_per_cycle_per_core(compute_dtype, engine)
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Optional[Path | str] = None, indent: int = 2) -> str:
        payload = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> HardwareSpec:
        amx_data = data.get("amx")
        host_data = data.get("host")
        return cls(
            name=data["name"],
            cores=int(data["cores"]),
            ghz=float(data["ghz"]),
            vec_regs=int(data["vec_regs"]),
            vec_bytes=int(data["vec_bytes"]),
            fma_units=float(data["fma_units"]),
            fma_latency=float(data["fma_latency"]),
            load_ports=float(data["load_ports"]),
            store_ports=float(data["store_ports"]),
            half_vec_fma_cost=float(data["half_vec_fma_cost"]),
            widen_scalar_alu_cost=float(data["widen_scalar_alu_cost"]),
            widen_vec_alu_cost=float(data["widen_vec_alu_cost"]),
            has_avx512_fp16=bool(data["has_avx512_fp16"]),
            l1=CacheLevel(**data["l1"]),
            l2=CacheLevel(**data["l2"]),
            l3=CacheLevel(**data["l3"]),
            dram=CacheLevel(**data["dram"]),
            tlb=TlbSpec(**data["tlb"]),
            sync=SyncSpec(**data["sync"]),
            amx=AmxSpec(**amx_data) if amx_data is not None else None,
            tile_efficiency=float(data.get("tile_efficiency", 1.0)),
            tile_efficiency_f32=float(data.get("tile_efficiency_f32", 0.0)),
            tile_call_oh_cy=float(data.get("tile_call_oh_cy", 0.0)),
            coherency_handoff_bpc=float(data.get("coherency_handoff_bpc", 0.0)),
            host=HostProfile(**host_data) if host_data is not None else HostProfile(),
        )

    @classmethod
    def from_json(cls, path_or_str: Path | str) -> HardwareSpec:
        p = Path(path_or_str)
        raw = p.read_text(encoding="utf-8") if p.exists() else str(path_or_str)
        return cls.from_dict(json.loads(raw))


# ---------------------------------------------------------------------------
# Architectural presets from CPU datasheets and sol/ microbenchmarks
# ---------------------------------------------------------------------------


def granite_rapids_4c() -> HardwareSpec:
    """4-core Xeon 6 / Granite Rapids class (AVX-512, AMX-BF16/FP16, AVX-512 FP16).

    Clock and L3/DRAM/L2 bandwidths follow the sol/ empirical microbenchmarks
    reported in docs/SOL.md (310 GFLOPS f64 peak, 513 GB/s L2, 108 GB/s L3,
    57 GB/s DRAM). Microarchitectural widths come from the Redwood Cove /
    Granite Rapids core pipeline.
    """
    ghz = 310.0 / (4.0 * 32.0)  # 2.421875 GHz all-core AVX-512 turbo
    l2_bpc_1t = 513.0 / 4.0 / ghz
    l3_1t = 27.7 / ghz
    l3_agg = 108.0 / ghz
    dram_1t = 14.6 / ghz
    dram_agg = 57.0 / ghz
    return HardwareSpec(
        name="granite_rapids_4c",
        cores=4,
        ghz=ghz,
        vec_regs=32,
        vec_bytes=64,
        fma_units=2.0,
        fma_latency=4.0,
        load_ports=3.0,
        store_ports=2.0,
        half_vec_fma_cost=0.5,
        widen_scalar_alu_cost=1.0,
        widen_vec_alu_cost=0.5,
        has_avx512_fp16=True,
        l1=CacheLevel(
            name="L1",
            capacity_bytes=48 * 1024,
            associativity=12,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=192.0,
            bw_agg_bpc=4.0 * 192.0,
            latency_cycles=5.0,
            write_allocate_factor=1.5,
            prefetch_streams=32,
        ),
        l2=CacheLevel(
            name="L2",
            capacity_bytes=2 * 1024 * 1024,
            associativity=16,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=l2_bpc_1t,
            bw_agg_bpc=4.0 * l2_bpc_1t,
            latency_cycles=14.0,
            write_allocate_factor=1.5,
            prefetch_streams=32,
        ),
        l3=CacheLevel(
            name="L3",
            capacity_bytes=260 * 1024 * 1024,
            associativity=16,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=l3_1t,
            bw_agg_bpc=l3_agg,
            latency_cycles=60.0,
            write_allocate_factor=2.0,
            prefetch_streams=24,
        ),
        dram=CacheLevel(
            name="DRAM",
            capacity_bytes=64 * 1024 * 1024 * 1024,
            associativity=1,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=dram_1t,
            bw_agg_bpc=dram_agg,
            latency_cycles=220.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
        ),
        tlb=TlbSpec(
            page_bytes=4096,
            l1_entries=96,
            l2_entries=2048,
            l1_miss_cycles=8.0,
            l2_miss_cycles=45.0,
        ),
        sync=SyncSpec(fork_warm_ns=2000.0, fork_cold_ns=35000.0, phase_barrier_ns=1500.0),
        amx=AmxSpec(
            tile_regs=8,
            tile_m=16,
            tile_n=16,
            tile_k_bytes=64,
            tdp_cycles=16.0,
            tile_load_bpc=84.0,
            tile_load_l2_bpc=44.0,
            tile_cfg_cycles=220.0,
            split_line_factor=1.7,
            supports_bf16=True,
            supports_fp16=True,
        ),
    )


def granite_rapids_4c_no_amx_fp16() -> HardwareSpec:
    """Sapphire/Emerald Rapids class: AMX-BF16 present, no AMX-FP16 or AVX-512 FP16."""
    base = granite_rapids_4c()
    assert base.amx is not None
    return replace(
        base,
        name="emerald_rapids_4c",
        has_avx512_fp16=False,
        amx=replace(base.amx, supports_fp16=False),
    )


def skylake_4c() -> HardwareSpec:
    """4-core Xeon Skylake-SP class (2.80 GHz, AVX-512F, 1 MB L2, 33 MB L3, no AMX)."""
    ghz = 2.80
    return HardwareSpec(
        name="skylake_4c",
        cores=4,
        ghz=ghz,
        vec_regs=32,
        vec_bytes=64,
        fma_units=2.0,
        fma_latency=4.0,
        load_ports=2.0,
        store_ports=1.0,
        half_vec_fma_cost=0.5,
        widen_scalar_alu_cost=1.0,
        widen_vec_alu_cost=0.5,
        has_avx512_fp16=False,
        l1=CacheLevel(
            name="L1",
            capacity_bytes=32 * 1024,
            associativity=8,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=128.0,
            bw_agg_bpc=4.0 * 128.0,
            latency_cycles=4.0,
            write_allocate_factor=1.5,
            prefetch_streams=24,
        ),
        l2=CacheLevel(
            name="L2",
            capacity_bytes=1 * 1024 * 1024,
            associativity=16,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=42.0,
            bw_agg_bpc=4.0 * 42.0,
            latency_cycles=14.0,
            write_allocate_factor=1.5,
            prefetch_streams=24,
        ),
        l3=CacheLevel(
            name="L3",
            capacity_bytes=33 * 1024 * 1024,
            associativity=11,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=10.5,
            bw_agg_bpc=34.0,
            latency_cycles=60.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
        ),
        dram=CacheLevel(
            name="DRAM",
            capacity_bytes=64 * 1024 * 1024 * 1024,
            associativity=1,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=6.0,
            bw_agg_bpc=50.0 / ghz,
            latency_cycles=210.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
        ),
        tlb=TlbSpec(
            page_bytes=4096,
            l1_entries=64,
            l2_entries=1536,
            l1_miss_cycles=8.0,
            l2_miss_cycles=45.0,
        ),
        sync=SyncSpec(fork_warm_ns=2200.0, fork_cold_ns=35000.0, phase_barrier_ns=1500.0),
        amx=None,
    )


def haswell_2c() -> HardwareSpec:
    """2-core Xeon Haswell-EP class (2.53 GHz AVX2 turbo, 256 KB L2, 45 MB L3)."""
    ghz = 81.0 / (2.0 * 16.0)  # 2.53125 GHz from docs/SOL.md 81 GFLOPS f64
    dram_agg = 17.0 / ghz
    return HardwareSpec(
        name="haswell_2c",
        cores=2,
        ghz=ghz,
        vec_regs=16,
        vec_bytes=32,
        fma_units=2.0,
        fma_latency=5.0,
        load_ports=2.0,
        store_ports=1.0,
        half_vec_fma_cost=1.0,
        widen_scalar_alu_cost=1.0,
        widen_vec_alu_cost=0.5,
        has_avx512_fp16=False,
        l1=CacheLevel(
            name="L1",
            capacity_bytes=32 * 1024,
            associativity=8,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=64.0,
            bw_agg_bpc=2.0 * 64.0,
            latency_cycles=4.0,
            write_allocate_factor=1.5,
            prefetch_streams=16,
        ),
        l2=CacheLevel(
            name="L2",
            capacity_bytes=256 * 1024,
            associativity=8,
            line_bytes=64,
            shared=False,
            bw_per_core_bpc=38.0,
            bw_agg_bpc=2.0 * 38.0,
            latency_cycles=12.0,
            write_allocate_factor=1.5,
            prefetch_streams=16,
        ),
        l3=CacheLevel(
            name="L3",
            capacity_bytes=45 * 1024 * 1024,
            associativity=20,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=12.0,
            bw_agg_bpc=20.0,
            latency_cycles=50.0,
            write_allocate_factor=2.0,
            prefetch_streams=16,
        ),
        dram=CacheLevel(
            name="DRAM",
            capacity_bytes=64 * 1024 * 1024 * 1024,
            associativity=1,
            line_bytes=64,
            shared=True,
            bw_per_core_bpc=dram_agg * 0.85,
            bw_agg_bpc=dram_agg,
            latency_cycles=200.0,
            write_allocate_factor=2.0,
            prefetch_streams=12,
        ),
        tlb=TlbSpec(
            page_bytes=4096,
            l1_entries=64,
            l2_entries=1024,
            l1_miss_cycles=8.0,
            l2_miss_cycles=45.0,
        ),
        sync=SyncSpec(fork_warm_ns=2000.0, fork_cold_ns=35000.0, phase_barrier_ns=1500.0),
        amx=None,
    )


PRESETS = {
    "granite_rapids_4c": granite_rapids_4c,
    "emerald_rapids_4c": granite_rapids_4c_no_amx_fp16,
    "skylake_4c": skylake_4c,
    "haswell_2c": haswell_2c,
}


def get_preset(name: str) -> HardwareSpec:
    if name in PRESETS:
        return PRESETS[name]()
    p = Path(name)
    if p.exists():
        return HardwareSpec.from_json(p)
    raise ValueError(
        f"unknown machine preset or json path {name!r}; expected one of {sorted(PRESETS)}"
    )
