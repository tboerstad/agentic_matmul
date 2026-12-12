"""GEMM kernels written from solver schedules alone.

Each kernel here implements one Schedule printed by `python -m solver solve`
against this VM's calibrated HardwareSpec. Nothing is taken from the tuned
kernels in `matmul/`. See docs/SCRATCH_KERNELS.md.
"""
