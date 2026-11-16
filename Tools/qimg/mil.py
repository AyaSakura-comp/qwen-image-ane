"""MIL text writer + weight blob builder for direct ANE programs (format as used by ane_rt / maderix ANE)."""
import struct
import numpy as np

from lut import kmeans_lut

HEADER = ('program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3500.14.1"}, '
          '{"coremlc-version", "3500.32.1"}})]\n{\n')
DT_CODE = {"fp16": 1, "fp32": 2, "uint8": 3, "int8": 4, "uint4": 11, "uint2": 10, "uint3": 12, "uint6": 13}


def f16(x):
    return float(np.float16(x)).hex()


class Blob:
    """weight.bin: 64-byte file header + per-tensor 64-byte chunk headers, payload 64-byte aligned."""

    def __init__(self):
        self.parts = [bytearray(64)]
        self.size = 64
        self.count = 0

    def append(self, data: bytes, dtype: int) -> int:
        off = self.size
        n = len(data)
        pad = (-n) % 64
        hdr = bytearray(64)
        struct.pack_into("<IIQQ", hdr, 0, 0xDEADBEEF, dtype, n, off + 64)
        self.parts += [hdr, data, bytes(pad)]
        self.size += 64 + n + pad
        self.count += 1
        return off

    def finish(self) -> bytes:
        struct.pack_into("<II", self.parts[0], 0, self.count, 2)
        return b"".join(bytes(p) for p in self.parts)


def blobref(off):
    return f'BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({off}))'


def ty(shape, dt="fp16"):
    return f"tensor<{dt}, [{', '.join(str(int(s)) for s in shape)}]>"


class Weights:
    """Declares constant tensors (fp16 or LUT palettised) shared by all functions of a program."""

    def __init__(self, bits=4, group=8):
        self.blob = Blob()
        self.decl = []
        self.bits = bits
        self.group = group
        self.stats = {"params": 0, "bytes": 0}

    def fp16(self, name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float16)
        off = self.blob.append(a.tobytes(), 1)
        self.decl.append(f'{ty(a.shape)} {name} = const()[name = string("{name}"), val = {ty(a.shape)}({blobref(off)})];')
        self.stats["params"] += a.size
        self.stats["bytes"] += a.nbytes
        return name

    def lut_pre(self, name, packed, pal, shape, bits, group=8, conv=False):
        """Declare an already-palettised weight (e.g. from GPTQ-LUT): packed indices [N, K] + fp16 palette [N/G, E].
        conv=True declares the same payload as a 1x1 conv kernel [N, K, 1, 1] (palette [N/G, 1, 1, 1, E, 1])."""
        N, K = int(shape[0]), int(shape[1])
        E = 1 << bits
        offI = self.blob.append(bytes(packed), DT_CODE[f"uint{bits}"])
        offL = self.blob.append(np.ascontiguousarray(pal, np.float16).tobytes(), 1)
        shp, lsh = ([N, K, 1, 1], [N // group, 1, 1, 1, E, 1]) if conv else ([N, K], [N // group, 1, E, 1])
        self.decl.append(f'{ty(shp)} {name} = constexpr_lut_to_dense(indices = {ty(shp, f"uint{bits}")}({blobref(offI)}), '
                         f'lut = {ty(lsh)}({blobref(offL)}))[name = string("{name}")];')
        self.stats["params"] += N * K
        self.stats["bytes"] += len(packed) + pal.size * 2

    def lut(self, name, w, bits=None, group=None, conv_k=None, init="quantile"):
        """w [N, K] (or [N, K*kh*kw] reshaped from conv [N, K, kh, kw] when conv_k=(K, kh, kw)).
        init: k-means initialisation (lut.kmeans_lut); "cuberoot" is 3-8x more accurate at 8 bits."""
        bits = bits or self.bits
        group = group or self.group
        N = w.shape[0]
        w2 = w.reshape(N, -1)
        packed, lut, deq = kmeans_lut(w2, bits, group, init=init)
        E = 1 << bits
        offI = self.blob.append(packed, DT_CODE[f"uint{bits}"])
        offL = self.blob.append(lut.tobytes(), 1)
        if conv_k is None:
            shape = [N, w2.shape[1]]
            lshape = [N // group, 1, E, 1]
        else:
            shape = [N, *conv_k]
            lshape = [N // group, 1, 1, 1, E, 1]
        self.decl.append(f'{ty(shape)} {name} = constexpr_lut_to_dense(indices = {ty(shape, f"uint{bits}")}({blobref(offI)}), '
                         f'lut = {ty(lshape)}({blobref(offL)}))[name = string("{name}")];')
        self.stats["params"] += w2.size
        self.stats["bytes"] += len(packed) + lut.nbytes
        return deq.reshape(w.shape)


class Fn:
    """One MIL function body."""

    def __init__(self, name, inputs, weights: Weights):
        self.name = name
        self.inputs = inputs  # list of (name, shape)
        self.lines = []
        self.n = 0
        self.w = weights
        self.outputs = []

    def _v(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def line(self, s):
        self.lines.append("        " + s)

    # constants
    def scalar(self, x):
        nm = self._v("c")
        self.line(f'fp16 {nm} = const()[name = string("{nm}"), val = fp16({f16(x)})];')
        return nm

    def ints(self, xs):
        nm = self._v("i")
        self.line(f'tensor<int32, [{len(xs)}]> {nm} = const()[name = string("{nm}"), val = tensor<int32, [{len(xs)}]>([{", ".join(map(str, xs))}])];')
        return nm

    def int1(self, x):
        nm = self._v("a")
        self.line(f'int32 {nm} = const()[name = string("{nm}"), val = int32({x})];')
        return nm

    def boolc(self, b):
        nm = self._v("b")
        self.line(f'bool {nm} = const()[name = string("{nm}"), val = bool({"true" if b else "false"})];')
        return nm

    def strc(self, s):
        nm = self._v("s")
        self.line(f'string {nm} = const()[name = string("{nm}"), val = string("{s}")];')
        return nm

    def op(self, shape, call, name=None):
        nm = name or self._v("t")
        self.line(f'{ty(shape)} {nm} = {call}[name = string("{nm}")];')
        return nm

    # ops
    def linear(self, x, w, shape, name=None):
        return self.op(shape, f"linear(weight = {w}, x = {x})", name)

    def linear_b(self, x, w, b, shape, name=None):
        return self.op(shape, f"linear(bias = {b}, weight = {w}, x = {x})", name)

    def mul(self, a, b, shape, name=None):
        return self.op(shape, f"mul(x = {a}, y = {b})", name)

    def add(self, a, b, shape, name=None):
        return self.op(shape, f"add(x = {a}, y = {b})", name)

    def silu(self, x, shape, name=None):
        return self.op(shape, f"silu(x = {x})", name)

    def silu_tanh(self, x, shape, name=None):
        """SiLU as h * (1 + tanh(h)), h = x/2. The ANE's native silu/sigmoid is a coarse approximation (abs error up
        to 0.015 near |x| ~ 0.5; cos 0.9988 on VAE activations); its tanh is accurate to fp16 resolution."""
        h = self.mul(x, self.scalar(0.5), shape)
        t = self.add(self.tanh(h, shape), self.scalar(1.0), shape)
        return self.mul(h, t, shape, name)

    def gelu_tanh(self, x, shape):
        m = self.strc("TANH_APPROXIMATION")
        return self.op(shape, f"gelu(mode = {m}, x = {x})")

    def tanh(self, x, shape):
        return self.op(shape, f"tanh(x = {x})")

    def reshape(self, x, shape, name=None):
        s = self.ints(shape)
        return self.op(shape, f"reshape(shape = {s}, x = {x})", name)

    def transpose(self, x, perm, shape, name=None):
        p = self.ints(perm)
        return self.op(shape, f"transpose(perm = {p}, x = {x})", name)

    def concat(self, xs, axis, shape, name=None):
        ax = self.int1(axis)
        il = self.boolc(False)
        return self.op(shape, f"concat(axis = {ax}, interleave = {il}, values = ({', '.join(xs)}))", name)

    def split2(self, x, axis, a, b, shape_a, shape_b):
        ax = self.int1(axis)
        ss = self.ints([a, b])
        n1, n2 = self._v("p"), self._v("p")
        self.line(f'{ty(shape_a)} {n1}, {ty(shape_b)} {n2} = split(axis = {ax}, split_sizes = {ss}, x = {x})[name = string("{n1}")];')
        return n1, n2

    def layer_norm(self, x, axes, eps, shape, name=None):
        a = self.ints(axes)
        e = self.scalar(eps)
        return self.op(shape, f"layer_norm(axes = {a}, epsilon = {e}, x = {x})", name)

    def rms_norm(self, x, shape, axis=-1, weight=None, eps=1e-6, name=None):
        """RMSNorm over `axis` as layer_norm([x, -x]) (mean 0, var = mean(x^2)): no fp16 overflow from x^2."""
        ax = axis % len(shape)
        C = shape[ax]
        d2 = list(shape); d2[ax] = 2 * C
        neg = self.mul(x, self.scalar(-1.0), shape)
        cat = self.concat([x, neg], ax, d2)
        ln = self.layer_norm(cat, [ax], eps, d2)
        a, _ = self.split2(ln, ax, C, C, shape, shape)
        if weight is not None:
            return self.mul(a, weight, shape, name)
        return a

    def split(self, x, axis, sizes, shapes, names=None):
        ax = self.int1(axis)
        ss = self.ints(sizes)
        names = names or [self._v("p") for _ in sizes]
        lhs = ", ".join(f"{ty(s)} {n}" for n, s in zip(names, shapes))
        self.line(f'{lhs} = split(axis = {ax}, split_sizes = {ss}, x = {x})[name = string("{names[0]}")];')
        return names

    def rms_norm_rsq(self, x, shape, weight=None, eps=1e-6, prescale=1 / 16, name=None):
        """RMSNorm over the last axis as x * rsqrt(sum((x*c)^2) + eps*n*c^2); the caller folds sqrt(n)*c into `weight`.
        ~5x cheaper on the ANE than the concat trick. The ANE keeps the sum of squares in a wide format (probe:
        exact up to rms 524 even without pre-scale); the 1/16 pre-scale keeps it inside fp16 anyway up to rms ~360."""
        n = shape[-1]
        r_shape = list(shape[:-1]) + [1]
        xs = self.mul(x, self.scalar(prescale), shape) if prescale != 1 else x
        ax = self.ints([-1])
        kd = self.boolc(True)
        ss = self.op(r_shape, f"reduce_sum_square(axes = {ax}, keep_dims = {kd}, x = {xs})")
        e = self.scalar(eps * n * prescale * prescale)
        r = self.op(r_shape, f"rsqrt(epsilon = {e}, x = {ss})")
        if weight is None:
            return self.mul(x, r, shape, name)
        return self.mul(self.mul(x, r, shape), weight, shape, name)

    def rope_half(self, x, shape, cos, sin):
        """rotate-half RoPE on last axis; cos/sin broadcast ([.., S, 1, hd])."""
        hd = shape[-1]
        hs = list(shape); hs[-1] = hd // 2
        x1, x2 = self.split2(x, -1, hd // 2, hd // 2, hs, hs)
        nx2 = self.mul(x2, self.scalar(-1.0), hs)
        rot = self.concat([nx2, x1], len(shape) - 1, shape)
        return self.add(self.mul(x, cos, shape), self.mul(rot, sin, shape), shape)

    def matmul(self, a, b, shape, ty_=False, tx=False, name=None):
        bx, by = self.boolc(tx), self.boolc(ty_)
        return self.op(shape, f"matmul(transpose_x = {bx}, transpose_y = {by}, x = {a}, y = {b})", name)

    def softmax(self, x, shape, axis=-1):
        ax = self.int1(axis)
        return self.op(shape, f"softmax(axis = {ax}, x = {x})")

    def conv1x1(self, x, w, shape, name=None):
        """1x1 conv (channel-first linear): x [B, K, 1, S], w [N, K, 1, 1] -> [B, N, 1, S]."""
        pt = self.strc("custom")
        st = self.ints([1, 1])
        pd = self.ints([0, 0, 0, 0])
        dl = self.ints([1, 1])
        gr = self.int1(1)
        return self.op(shape, f"conv(dilations = {dl}, groups = {gr}, pad = {pd}, pad_type = {pt}, strides = {st}, weight = {w}, x = {x})", name)

    def conv(self, x, w, b, shape, pad=1, name=None):
        pt = self.strc("custom")
        st = self.ints([1, 1])
        pd = self.ints([pad, pad, pad, pad])
        dl = self.ints([1, 1])
        gr = self.int1(1)
        bias = f"bias = {b}, " if b is not None else ""
        return self.op(shape, f"conv({bias}dilations = {dl}, groups = {gr}, pad = {pd}, pad_type = {pt}, strides = {st}, weight = {w}, x = {x})", name)

    def conv_ex(self, x, w, b, shape, pad=(1, 1, 1, 1), strides=(1, 1), groups=1, name=None):
        """General 2-D conv: pad = (top, bottom, left, right), strides, groups (weight [N, K/groups, kh, kw])."""
        pt = self.strc("custom")
        st = self.ints(list(strides))
        pd = self.ints(list(pad))
        dl = self.ints([1, 1])
        gr = self.int1(groups)
        bias = f"bias = {b}, " if b is not None else ""
        return self.op(shape, f"conv({bias}dilations = {dl}, groups = {gr}, pad = {pd}, pad_type = {pt}, strides = {st}, weight = {w}, x = {x})", name)

    def upsample2x(self, x, shape):
        s = self.int1(2)
        return self.op(shape, f"upsample_nearest_neighbor(scale_factor_height = {s}, scale_factor_width = {s}, x = {x})")

    def pixel_shuffle2(self, x, shape):
        f = self.int1(2)
        return self.op(shape, f"pixel_shuffle(upscale_factor = {f}, x = {x})")

    def clip(self, x, lo, hi, shape, name=None):
        a, b = self.scalar(lo), self.scalar(hi)
        return self.op(shape, f"clip(alpha = {a}, beta = {b}, x = {x})", name)

    def output(self, name):
        self.outputs.append(name)

    def text(self):
        sig = ", ".join(f"{ty(s)} {n}" for n, s in self.inputs)
        body = "\n".join(["        " + d for d in self.w.decl] + self.lines)
        return f"    func {self.name}<ios18>({sig}) {{\n{body}\n    }} -> ({', '.join(self.outputs)});\n"


def program_text(fns):
    return HEADER + "".join(f.text() for f in fns) + "}\n"
