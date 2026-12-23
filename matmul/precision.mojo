"""The precision modes `matmul_dispatch` takes.

ACCURATE (the default) keeps every dtype at torch's default precision: f64
and f32 compute in their own dtype, f16 and bf16 accumulate in f32 (as torch
and MKL do). On AMX-BF16 parts without AMX-FP16 the f16 products themselves
are three exact bf16 ones (matmul/hilo.mojo); what is left out is at most
2^-16 of sum |a||b| per element, seen only where the products cancel. FAST
trades accuracy for speed where the hardware allows it:

  * f32 on an AMX part runs through the bf16 tiles (inputs rounded to bf16,
    f32 accumulation), like torch.set_float32_matmul_precision("medium").
  * f16 keeps native f16 arithmetic (f16 accumulation) on targets with
    avx512fp16, where that is 2x the f32 width.

Every other dtype, target and shape computes exactly as in ACCURATE.
"""


@fieldwise_init
struct Precision(Equatable, ImplicitlyCopyable, Movable, Writable):
    """The precision mode of a matmul. Pass as a compile-time parameter:
    `matmul_dispatch[DType.float32, Precision.FAST](c, a, b)`."""

    var _value: Int

    comptime ACCURATE = Precision(0)
    """f32/f64 in their own dtype, f16/bf16 accumulated in f32 (default)."""
    comptime FAST = Precision(1)
    """f32 through bf16 AMX tiles, f16 accumulated in f16 where faster."""

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def write_to(self, mut writer: Some[Writer]):
        writer.write("FAST" if self._value == 1 else "ACCURATE")
