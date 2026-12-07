"""The data types the kernels speak in.

`Matrix` owns a row-major buffer. `Tile` is a window into one, so a kernel can
name a sub-block of A, B, C or a packed panel without raw offset arithmetic.
"""

from std.collections import List


@always_inline
def compute_dtype[dtype: DType]() -> DType:
    """The dtype the arithmetic runs in. AVX-512 has no bf16 FMA, so bf16 is
    stored as bf16 and computed in f32. Every other dtype computes as itself."""
    return DType.float32 if dtype == DType.bfloat16 else dtype


@fieldwise_init
struct Tile[dtype: DType, origin: Origin](Copyable):
    """A rows x cols window into a row-major buffer whose rows sit `stride`
    elements apart. A store through an immutable origin is a type error."""

    var ptr: UnsafePointer[Scalar[Self.dtype], Self.origin]
    var rows: Int
    var cols: Int
    var stride: Int

    @always_inline
    def row(self, r: Int) -> UnsafePointer[Scalar[Self.dtype], Self.origin]:
        """Pointer to the start of row r."""
        return self.ptr + r * self.stride

    @always_inline
    def sub(self, r0: Int, c0: Int) -> Self:
        """The window from element (r0, c0) to this one's bottom-right corner."""
        return Self(
            self.row(r0) + c0, self.rows - r0, self.cols - c0, self.stride
        )


struct Matrix[dtype: DType = DType.float64](Movable):
    """A dense rows x cols matrix in row-major order."""

    var data: List[Scalar[Self.dtype]]
    var rows: Int
    var cols: Int

    def __init__(out self, rows: Int, cols: Int):
        """A rows x cols matrix of zeros."""
        self = Self(rows, cols, fill=Scalar[Self.dtype](0))

    def __init__(out self, rows: Int, cols: Int, *, fill: Scalar[Self.dtype]):
        """A rows x cols matrix with every element set to `fill`."""
        self.rows = rows
        self.cols = cols
        self.data = List[Scalar[Self.dtype]](length=rows * cols, fill=fill)

    @staticmethod
    def from_rows(rows: List[List[Scalar[Self.dtype]]]) -> Self:
        """Build a matrix from a list of equal-length rows."""
        var r = len(rows)
        var c = len(rows[0]) if r > 0 else 0
        var m = Self(r, c)
        for i in range(r):
            for j in range(c):
                m[i, j] = rows[i][j]
        return m^

    def __getitem__(self, row: Int, col: Int) -> Scalar[Self.dtype]:
        return self.data[row * self.cols + col]

    def __setitem__(mut self, row: Int, col: Int, val: Scalar[Self.dtype]):
        self.data[row * self.cols + col] = val

    def view(ref self) -> Tile[Self.dtype, origin_of(self.data)]:
        """The whole matrix as a `Tile`."""
        return Tile(self.data.unsafe_ptr(), self.rows, self.cols, self.cols)

    def print(self):
        for i in range(self.rows):
            var line = String("[")
            for j in range(self.cols):
                if j > 0:
                    line += ", "
                line += String(self[i, j])
            print(line + "]")
