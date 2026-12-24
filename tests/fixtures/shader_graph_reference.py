"""An independent float64 CPU evaluator of material graph instructions, for tests.

Written from Blender 5.2's published node formulas (Cycles' SVM): every op of
`raywarp.scene.model.shader_graph` evaluated in Python floats (float64) from its input values.
Hashes read the float32 bits of their inputs (as the device does), so the reference and the device
differ only by float32 rounding, except next to a discontinuity (a floor, a comparison).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

import numpy as np

from raywarp.scene.model import shader_graph as sg

M32 = 0xFFFFFFFF


def _u32(x: int) -> int:
  return x & M32


def _rot(x: int, k: int) -> int:
  return _u32((x << k) | (x >> (32 - k)))


def _final(a: int, b: int, c: int) -> int:
  c ^= b
  c = _u32(c - _rot(b, 14))
  a ^= c
  a = _u32(a - _rot(c, 11))
  b ^= a
  b = _u32(b - _rot(a, 25))
  c ^= b
  c = _u32(c - _rot(b, 16))
  a ^= c
  a = _u32(a - _rot(c, 4))
  b ^= a
  b = _u32(b - _rot(a, 14))
  c ^= b
  c = _u32(c - _rot(b, 24))
  return c


def hash_uint(*k: int) -> int:
  """Jenkins lookup3 hashword of 1-4 words (Cycles' hash_uint..hash_uint4)."""
  n = len(k)
  a = b = c = _u32(0xDEADBEEF + (n << 2) + 13)
  k = tuple(_u32(v) for v in k)
  if n == 4:
    a, b, c = _u32(a + k[0]), _u32(b + k[1]), _u32(c + k[2])
    a = _u32(a - c)
    a ^= _rot(c, 4)
    c = _u32(c + b)
    b = _u32(b - a)
    b ^= _rot(a, 6)
    a = _u32(a + c)
    c = _u32(c - b)
    c ^= _rot(b, 8)
    b = _u32(b + a)
    a = _u32(a - c)
    a ^= _rot(c, 16)
    c = _u32(c + b)
    b = _u32(b - a)
    b ^= _rot(a, 19)
    a = _u32(a + c)
    c = _u32(c - b)
    c ^= _rot(b, 4)
    b = _u32(b + a)
    a = _u32(a + k[3])
    return _final(a, b, c)
  if n >= 3:
    c = _u32(c + k[2])
  if n >= 2:
    b = _u32(b + k[1])
  a = _u32(a + k[0])
  return _final(a, b, c)


def _bits(x: float) -> int:
  return struct.unpack("<I", struct.pack("<f", x))[0]


def hash_float(*k: float) -> float:
  """Cycles' hash_floatN_to_float: the hash of the float32 bits, in [0, 1]."""
  return float(np.float32(hash_uint(*(_bits(v) for v in k)))) * (1.0 / 4294967296.0)


def _s32(x: int) -> int:
  x &= M32
  return x - (1 << 32) if x >= 1 << 31 else x


def hash_pcg(*k: int) -> tuple[float, ...]:
  """Cycles' hash_intN_to_floatN (PCG 2-4D), in [0, 1]."""
  v = [_u32(x * 1664525 + 1013904223) for x in k]
  n = len(v)

  def mix() -> None:
    if n == 2:
      v[0] = _u32(v[0] + v[1] * 1664525)
      v[1] = _u32(v[1] + v[0] * 1664525)
    elif n == 3:
      v[0] = _u32(v[0] + v[1] * v[2])
      v[1] = _u32(v[1] + v[2] * v[0])
      v[2] = _u32(v[2] + v[0] * v[1])
    else:
      v[0] = _u32(v[0] + v[1] * v[3])
      v[1] = _u32(v[1] + v[2] * v[0])
      v[2] = _u32(v[2] + v[0] * v[1])
      v[3] = _u32(v[3] + v[1] * v[2])

  mix()
  for i in range(n):
    v[i] = _u32(v[i] ^ _u32(_s32(v[i]) >> 16))
  mix()
  return tuple(float(np.float32(x & 0x7FFFFFFF)) / float(np.float32(0x7FFFFFFF)) for x in v)


# Perlin noise -------------------------------------------------------------------------------------


def _fade(t: float) -> float:
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _neg(v: float, c: int) -> float:
  return -v if c else v


def _grad(h: int, f: Sequence[float]) -> float:
  if len(f) == 1:
    h &= 15
    return _neg(1 + (h & 7), h & 8) * f[0]
  if len(f) == 2:
    h &= 7
    u, v = (f[0], 2.0 * f[1]) if h < 4 else (f[1], 2.0 * f[0])
    return _neg(u, h & 1) + _neg(v, h & 2)
  if len(f) == 3:
    h &= 15
    u = f[0] if h < 8 else f[1]
    vt = f[0] if h in (12, 14) else f[2]
    v = f[1] if h < 4 else vt
    return _neg(u, h & 1) + _neg(v, h & 2)
  h &= 31
  u = f[0] if h < 24 else f[1]
  v = f[1] if h < 16 else f[2]
  s = f[2] if h < 8 else f[3]
  return _neg(u, h & 1) + _neg(v, h & 2) + _neg(s, h & 4)


def perlin(p: Sequence[float]) -> float:
  """Unscaled Perlin noise of len(p) dimensions: the multilinear blend of the corner gradients."""
  d = len(p)
  base = [math.floor(x) for x in p]
  frac = [x - b for x, b in zip(p, base, strict=True)]
  w = [_fade(f) for f in frac]
  total = 0.0
  for corner in range(1 << d):
    bits = [(corner >> i) & 1 for i in range(d)]
    h = hash_uint(*(int(b) + o for b, o in zip(base, bits, strict=True)))
    g = _grad(h, [f - o for f, o in zip(frac, bits, strict=True)])
    weight = 1.0
    for i in range(d):
      weight *= w[i] if bits[i] else 1.0 - w[i]
    total += weight * g
  return total


_NOISE_SCALE = {1: 0.25, 2: 0.6616, 3: 0.9820, 4: 0.8344}


def snoise(p: Sequence[float]) -> float:
  q = [math.fmod(x, 100000.0) + (0.5 if abs(x) >= 1000000.0 else 0.0) for x in p]
  return _NOISE_SCALE[len(p)] * perlin(q)


def _scale(p: Sequence[float], s: float) -> list[float]:
  return [x * s for x in p]


def _add_offset(p: Sequence[float], q: Sequence[float]) -> list[float]:
  """p + a seed offset, rounded as Cycles' float32 sum: at offsets near 100-200 that rounding
  (~1e-5) dominates every other difference from a float64 evaluation."""
  return [float(np.float32(a + b)) for a, b in zip(p, q, strict=True)]


def fbm(p, detail, rough, lac, normalize):
  fscale, amp, maxamp, total = 1.0, 1.0, 0.0, 0.0
  for _ in range(int(detail) + 1):
    t = snoise(_scale(p, fscale))
    total += t * amp
    maxamp += amp
    amp *= rough
    fscale *= lac
  rmd = detail - math.floor(detail)
  if rmd != 0.0:
    t = snoise(_scale(p, fscale))
    s2 = total + t * amp
    if normalize:
      return (1 - rmd) * (0.5 * total / maxamp + 0.5) + rmd * (0.5 * s2 / (maxamp + amp) + 0.5)
    return (1 - rmd) * total + rmd * s2
  return 0.5 * total / maxamp + 0.5 if normalize else total


def multi_fractal(p, detail, rough, lac):
  value, pwr = 1.0, 1.0
  for _ in range(int(detail) + 1):
    value *= pwr * snoise(p) + 1.0
    pwr *= rough
    p = _scale(p, lac)
  rmd = detail - math.floor(detail)
  if rmd != 0.0:
    value *= rmd * pwr * snoise(p) + 1.0
  return value


def hetero_terrain(p, detail, rough, lac, offset):
  pwr = rough
  value = offset + snoise(p)
  p = _scale(p, lac)
  for _ in range(1, int(detail) + 1):
    value += (snoise(p) + offset) * pwr * value
    pwr *= rough
    p = _scale(p, lac)
  rmd = detail - math.floor(detail)
  if rmd != 0.0:
    value += rmd * (snoise(p) + offset) * pwr * value
  return value


def hybrid(p, detail, rough, lac, offset, gain):
  pwr, value, weight, i = 1.0, 0.0, 1.0, 0
  while weight > 0.001 and i <= int(detail):
    weight = min(weight, 1.0)
    signal = (snoise(p) + offset) * pwr
    pwr *= rough
    value += weight * signal
    weight *= gain * signal
    p = _scale(p, lac)
    i += 1
  rmd = detail - math.floor(detail)
  if rmd != 0.0 and weight > 0.001:
    weight = min(weight, 1.0)
    value += rmd * weight * (snoise(p) + offset) * pwr
  return value


def ridged(p, detail, rough, lac, offset, gain):
  pwr = rough
  signal = (offset - abs(snoise(p))) ** 2
  value, weight = signal, 1.0
  for _ in range(1, int(detail) + 1):
    p = _scale(p, lac)
    weight = min(max(signal * gain, 0.0), 1.0)
    signal = (offset - abs(snoise(p))) ** 2 * weight
    value += signal * pwr
    pwr *= rough
  return value


def noise_select(p, detail, rough, lac, offset, gain, kind, normalize):
  if kind == 0:
    return multi_fractal(p, detail, rough, lac)
  if kind == 1:
    return fbm(p, detail, rough, lac, normalize)
  if kind == 2:
    return hybrid(p, detail, rough, lac, offset, gain)
  if kind == 3:
    return ridged(p, detail, rough, lac, offset, gain)
  return hetero_terrain(p, detail, rough, lac, offset)


def _seed(seed: float, d: int) -> list[float]:
  # The offsets are float32 in Cycles: they are added to float32 coordinates.
  if d == 1:
    return [float(np.float32(100.0 + hash_float(seed) * 100.0))]
  return [float(np.float32(100.0 + hash_float(seed, float(i)) * 100.0)) for i in range(d)]


def noise_texture(vector, w, scale, detail, rough, lac, offset, gain, distortion, kind, dims, normalize):
  """(Fac, color) of the Noise Texture."""
  detail = min(max(detail, 0.0), 15.0)
  rough = max(rough, 0.0)
  full = [vector[0] * scale, vector[1] * scale, vector[2] * scale, w * scale]
  p = {1: [full[3]], 2: full[:2], 3: full[:3], 4: full}[dims]
  if distortion != 0.0:
    p = [x + snoise(_add_offset(p, _seed(float(i), dims))) * distortion for i, x in enumerate(p)]
  value = noise_select(p, detail, rough, lac, offset, gain, kind, normalize)
  s = 1.0 if dims == 1 else float(dims)
  g = noise_select(_add_offset(p, _seed(s, dims)), detail, rough, lac, offset, gain, kind, normalize)
  b = noise_select(_add_offset(p, _seed(s + 1.0, dims)), detail, rough, lac, offset, gain, kind, normalize)
  return value, (value, g, b)


# Voronoi ------------------------------------------------------------------------------------------


def _jitter(cell: Sequence[float]) -> list[float]:
  d = len(cell)
  if d == 1:
    return [hash_float(cell[0])]
  return list(hash_pcg(*(int(c) for c in cell)))


def _cell_color(cell: Sequence[float]) -> tuple[float, float, float]:
  d = len(cell)
  if d == 1:
    return (hash_float(cell[0]), hash_float(cell[0], 1.0), hash_float(cell[0], 2.0))
  if d == 2:
    return hash_pcg(int(cell[0]), int(cell[1]), 0)
  return hash_pcg(*(int(c) for c in cell))[:3]


def _dist(a, b, metric, exponent):
  if len(a) == 1:
    return abs(b[0] - a[0])
  d = [abs(x - y) for x, y in zip(a, b, strict=True)]
  if metric == 0:
    return math.sqrt(sum(x * x for x in d))
  if metric == 1:
    return sum(d)
  if metric == 2:
    return max(d)
  return sum(x**exponent for x in d) ** (1.0 / exponent)


def _cells(d: int, r: int):
  import itertools

  for off in itertools.product(range(-r, r + 1), repeat=d):
    yield list(reversed(off))  # x fastest


def voronoi_octave(coord, feature, metric, exponent, randomness, smoothness):
  cell = [math.floor(c) for c in coord]
  local = [c - f for c, f in zip(coord, cell, strict=True)]
  d = len(coord)
  if feature == 2 and smoothness != 0.0:
    sd, sc, sp, h = 0.0, [0.0, 0.0, 0.0], [0.0] * d, -1.0
    for off in _cells(d, 2):
      c = [a + b for a, b in zip(cell, off, strict=True)]
      pt = [o + j * randomness for o, j in zip(off, _jitter(c), strict=True)]
      dist = _dist(pt, local, metric, exponent)
      if h == -1.0:
        h = 1.0
      else:
        x = 0.5 + 0.5 * (sd - dist) / smoothness
        h = 0.0 if x < 0.0 else 1.0 if x >= 1.0 else (3.0 - 2.0 * x) * x * x
      corr = smoothness * h * (1.0 - h)
      sd = (1 - h) * sd + h * dist - corr
      corr /= 1.0 + 3.0 * smoothness
      col = _cell_color(c)
      sc = [(1 - h) * a + h * b - corr for a, b in zip(sc, col, strict=True)]
      sp = [(1 - h) * a + h * b - corr for a, b in zip(sp, pt, strict=True)]
    return sd, sc, [a + b for a, b in zip(cell, sp, strict=True)]
  best = []
  for off in _cells(d, 1):
    c = [a + b for a, b in zip(cell, off, strict=True)]
    pt = [o + j * randomness for o, j in zip(off, _jitter(c), strict=True)]
    best.append((_dist(pt, local, metric, exponent), off, pt))
  # Stable: the first of equal distances wins (the device's strict `<`).
  order = sorted(range(len(best)), key=lambda i: (best[i][0], i))
  dist, off, pt = best[order[1 if feature == 1 else 0]]
  c = [a + b for a, b in zip(cell, off, strict=True)]
  return dist, list(_cell_color(c)), [a + b for a, b in zip(pt, cell, strict=True)]


def voronoi_edge(coord, randomness):
  cell = [math.floor(c) for c in coord]
  local = [c - f for c, f in zip(coord, cell, strict=True)]
  d = len(coord)
  if d == 1:
    pts = {o: o + hash_float(cell[0] + o) * randomness for o in (-2, -1, 0, 1, 2)}
    near = min((-1, 0, 1), key=lambda o: (abs(pts[o] - local[0]), {0: 0, -1: 1, 1: 2}[o]))
    return min(abs(local[0] - (pts[near] + pts[near - 1]) / 2.0), abs((pts[near] + pts[near + 1]) / 2.0 - local[0]))
  vecs = []
  for off in _cells(d, 1):
    c = [a + b for a, b in zip(cell, off, strict=True)]
    vecs.append([o + j * randomness - lp for o, j, lp in zip(off, _jitter(c), local, strict=True)])
  closest = min(vecs, key=lambda v: sum(x * x for x in v))
  best = math.inf
  for v in vecs:
    perp = [a - b for a, b in zip(v, closest, strict=True)]
    n2 = sum(x * x for x in perp)
    if n2 > 0.0001:
      n = math.sqrt(n2)
      best = min(best, sum((a + b) / 2.0 * p / n for a, b, p in zip(closest, v, perp, strict=True)))
  return best


def voronoi_radius(coord, randomness):
  cell = [math.floor(c) for c in coord]
  local = [c - f for c, f in zip(coord, cell, strict=True)]
  d = len(coord)

  def point(off):
    c = [a + b for a, b in zip(cell, off, strict=True)]
    return [o + j * randomness for o, j in zip(off, _jitter(c), strict=True)]

  cands = [(sum((a - b) ** 2 for a, b in zip(point(off), local, strict=True)), off) for off in _cells(d, 1)]
  _, off0 = min(cands, key=lambda t: t[0])
  p0 = point(off0)
  best = None
  for off in _cells(d, 1):
    if not any(off):
      continue
    o = [a + b for a, b in zip(off, off0, strict=True)]
    p = point(o)
    d2 = sum((a - b) ** 2 for a, b in zip(p0, p, strict=True))
    if best is None or d2 < best[0]:
      best = (d2, p)
  return math.sqrt(best[0]) / 2.0


def voronoi_texture(
  vector, w, scale, detail, rough, lac, smooth, exponent, randomness, feature, dims, metric, normalize, output
):
  detail = min(max(detail, 0.0), 15.0)
  rough = min(max(rough, 0.0), 1.0)
  randomness = min(max(randomness, 0.0), 1.0)
  smooth = min(max(smooth / 2.0, 0.0), 0.5)
  full = [vector[0] * scale, vector[1] * scale, vector[2] * scale, w * scale]
  co = {1: [full[3]], 2: full[:2], 3: full[:3], 4: full}[dims]
  zero = detail == 0.0 or rough == 0.0
  half = 0.5 + 0.5 * randomness
  if feature == 3:
    if output != 0:
      return 0.0
    amp, max_amp, fs, dist = 1.0, half, 1.0, 8.0
    for i in range(int(math.ceil(detail)) + 1):
      od = voronoi_edge(_scale(co, fs), randomness)
      if zero:
        dist = od
        break
      if i <= detail:
        max_amp = (1 - amp) * max_amp + amp * half / fs
        dist = (1 - amp) * dist + amp * min(dist, od / fs)
        fs *= lac
        amp *= rough
      else:
        rmd = detail - math.floor(detail)
        if rmd != 0.0:
          la = (1 - amp) * max_amp + amp * half / fs
          max_amp = (1 - rmd) * max_amp + rmd * la
          ld = (1 - amp) * dist + amp * min(dist, od / fs)
          dist = (1 - rmd) * dist + rmd * min(dist, ld)
    return dist / max_amp if normalize else dist
  if feature == 4:
    return voronoi_radius(co, randomness) if output == 4 else 0.0
  maxd = half if dims == 1 else _dist([0.0] * dims, [half] * dims, metric, exponent)
  if feature == 1:
    maxd *= 2.0
  amp, max_amp, fs = 1.0, 0.0, 1.0
  dist, col, pos = 0.0, [0.0, 0.0, 0.0], [0.0] * dims
  for i in range(int(math.ceil(detail)) + 1):
    od, oc, op = voronoi_octave(_scale(co, fs), feature, metric, exponent, randomness, smooth)
    if zero:
      max_amp, dist, col, pos = 1.0, od, oc, op
      break
    if i <= detail:
      max_amp += amp
      dist += od * amp
      col = [a + b * amp for a, b in zip(col, oc, strict=True)]
      pos = [(1 - amp) * a + amp * b / fs for a, b in zip(pos, op, strict=True)]
      fs *= lac
      amp *= rough
    else:
      rmd = detail - math.floor(detail)
      if rmd != 0.0:
        max_amp = (1 - rmd) * max_amp + rmd * (max_amp + amp)
        dist = (1 - rmd) * dist + rmd * (dist + od * amp)
        col = [(1 - rmd) * a + rmd * (a + b * amp) for a, b in zip(col, oc, strict=True)]
        inner = [(1 - amp) * a + amp * b / fs for a, b in zip(pos, op, strict=True)]
        pos = [(1 - rmd) * a + rmd * b for a, b in zip(pos, inner, strict=True)]
  if normalize:
    dist /= max_amp * maxd
    col = [c / max_amp for c in col]
  pos = [p / scale if scale != 0.0 else 0.0 for p in pos]
  packed = {1: [0.0, 0.0, 0.0, pos[0]], 2: [*pos, 0.0, 0.0], 3: [*pos, 0.0], 4: pos}[dims]
  return [dist, col, packed[:3], packed[3], 0.0][output]


# Closed forms -------------------------------------------------------------------------------------


def _math(op: int, a: float, b: float, c: float) -> float:
  name = sg.enum_name("math.operation", op)

  def sd(x, y):
    return x / y if y != 0.0 else 0.0

  def fr(x):
    return x - math.floor(x)

  def spow(x, y):
    if x < 0.0 and y != math.trunc(y):
      return 0.0
    if y == 0.0:
      return 1.0
    if x == 0.0:
      return 0.0
    return math.copysign(abs(x) ** y, 1.0 if x > 0.0 or math.fmod(-y, 2.0) == 0.0 else -1.0)

  def smin(x, y, k):
    if k != 0.0:
      h = max(k - abs(x - y), 0.0) / k
      return min(x, y) - h**3 * k / 6.0
    return min(x, y)

  return {
    "ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b, "DIVIDE": lambda: sd(a, b),
    "SINE": lambda: math.sin(a), "COSINE": lambda: math.cos(a), "TANGENT": lambda: math.tan(a),
    "ARCSINE": lambda: math.asin(min(max(a, -1.0), 1.0)), "ARCCOSINE": lambda: math.acos(min(max(a, -1.0), 1.0)),
    "ARCTANGENT": lambda: math.atan(a), "POWER": lambda: spow(a, b),
    "LOGARITHM": lambda: 0.0 if a <= 0.0 or b <= 0.0 else sd(math.log(a), math.log(b)),
    "MINIMUM": lambda: min(a, b), "MAXIMUM": lambda: max(a, b), "ROUND": lambda: math.floor(a + 0.5),
    "LESS_THAN": lambda: float(a < b), "GREATER_THAN": lambda: float(a > b),
    "MODULO": lambda: math.fmod(a, b) if b != 0.0 else 0.0, "ABSOLUTE": lambda: abs(a),
    "ARCTAN2": lambda: 0.0 if a == 0.0 and b == 0.0 else math.atan2(a, b), "FLOOR": lambda: math.floor(a),
    "CEIL": lambda: math.ceil(a), "FRACT": lambda: fr(a), "SQRT": lambda: math.sqrt(max(a, 0.0)),
    "INVERSE_SQRT": lambda: 1.0 / math.sqrt(a) if a > 0.0 else 0.0,
    "SIGN": lambda: 0.0 if a == 0.0 else math.copysign(1.0, a), "EXPONENT": lambda: math.exp(a),
    "RADIANS": lambda: math.radians(a), "DEGREES": lambda: math.degrees(a), "SINH": lambda: math.sinh(a),
    "COSH": lambda: math.cosh(a), "TANH": lambda: math.tanh(a), "TRUNC": lambda: float(math.trunc(a)),
    "SNAP": lambda: math.floor(sd(a, b)) * b, "WRAP": lambda: a - (b - c) * math.floor((a - c) / (b - c)) if b != c else c,
    "COMPARE": lambda: float(a == b or abs(a - b) <= max(c, 1.1920929e-07)), "MULTIPLY_ADD": lambda: a * b + c,
    "PINGPONG": lambda: abs(fr((a - b) / (b * 2.0)) * b * 2.0 - b) if b != 0.0 else 0.0,
    "SMOOTH_MIN": lambda: smin(a, b, c), "SMOOTH_MAX": lambda: -smin(-a, -b, c),
    "FLOORED_MODULO": lambda: a - math.floor(a / b) * b if b != 0.0 else 0.0,
  }[name]()  # fmt: skip


def vector_math(op: int, a, b, c, s):
  """(vector, value) of the Vector Math node."""
  name = sg.enum_name("vector_math.operation", op)
  a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
  sd = np.divide(a, b, out=np.zeros(3), where=b != 0.0)

  def nrm(v):
    n = float(np.linalg.norm(v))
    return v / n if n != 0.0 else v

  if name in ("DOT_PRODUCT", "DISTANCE", "LENGTH"):
    return np.zeros(3), {
      "DOT_PRODUCT": float(a @ b),
      "DISTANCE": float(np.linalg.norm(a - b)),
      "LENGTH": float(np.linalg.norm(a)),
    }[name]
  if name == "REFRACT":
    n = nrm(b)
    k = 1.0 - s * s * (1.0 - (n @ a) ** 2)
    v = np.zeros(3) if k < 0.0 else s * a - (s * (n @ a) + math.sqrt(k)) * n
  elif name == "PROJECT":
    lb = float(b @ b)
    v = (a @ b) / lb * b if lb != 0.0 else np.zeros(3)
  else:
    v = {
      "ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b, "DIVIDE": lambda: sd,
      "CROSS_PRODUCT": lambda: np.cross(a, b), "REFLECT": lambda: a - 2.0 * (nrm(b) @ a) * nrm(b),
      "SCALE": lambda: a * s, "NORMALIZE": lambda: nrm(a), "SNAP": lambda: np.floor(sd) * b,
      "FLOOR": lambda: np.floor(a), "CEIL": lambda: np.ceil(a),
      "MODULO": lambda: np.where(b != 0.0, np.fmod(a, np.where(b != 0.0, b, 1.0)), 0.0),
      "FRACTION": lambda: a - np.floor(a), "ABSOLUTE": lambda: np.abs(a), "MINIMUM": lambda: np.minimum(a, b),
      "MAXIMUM": lambda: np.maximum(a, b),
      "WRAP": lambda: np.array([_math(34, x, y, z) for x, y, z in zip(a, b, c, strict=True)]),
      "SINE": lambda: np.sin(a), "COSINE": lambda: np.cos(a), "TANGENT": lambda: np.tan(a),
      "FACEFORWARD": lambda: a if c @ b < 0.0 else -a, "MULTIPLY_ADD": lambda: a * b + c,
      "POWER": lambda: np.array([_math(10, x, y, 0.0) for x, y in zip(a, b, strict=True)]),
      "SIGN": lambda: np.array([_math(25, x, 0.0, 0.0) for x in a]), "ROUND": lambda: np.floor(a + 0.5),
    }[name]()  # fmt: skip
  return np.asarray(v, float), 0.0


def euler(r) -> np.ndarray:
  """Blender's XYZ Euler rotation matrix Rz Ry Rx."""
  cx, cy, cz = (math.cos(x) for x in r)
  sx, sy, sz = (math.sin(x) for x in r)
  rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
  ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
  rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
  return rz @ ry @ rx


def mapping(kind, v, loc, rot, scale):
  v, loc, scale = (np.asarray(x, float) for x in (v, loc, scale))
  m = euler(rot)

  def sd(x, y):
    return np.divide(x, y, out=np.zeros(3), where=y != 0.0)

  if kind == 0:
    return m @ (v * scale) + loc
  if kind == 1:
    return sd(m.T @ (v - loc), scale)
  if kind == 2:
    return m @ (v * scale)
  out = m @ sd(v, scale)
  n = np.linalg.norm(out)
  return out / n if n else out


def _rgb_to_hsv_cycles(rgb):
  cmax, cmin = max(rgb), min(rgb)
  d = cmax - cmin
  s = d / cmax if cmax != 0.0 else 0.0
  h = 0.0
  if s != 0.0:
    cc = [(cmax - x) / d for x in rgb]
    h = cc[2] - cc[1] if rgb[0] == cmax else 2.0 + cc[0] - cc[2] if rgb[1] == cmax else 4.0 + cc[1] - cc[0]
    h /= 6.0
    h = h + 1.0 if h < 0.0 else h
  return (h, s, cmax)


def hsv_to_rgb(c):
  h, s, v = c
  if s == 0.0:
    return (v, v, v)
  h = 0.0 if h == 1.0 else h
  h *= 6.0
  i = math.floor(h)
  f = h - i
  p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
  # Cycles' if-chain: a sector outside 0-4 (h outside [0, 1)) takes the last branch.
  return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v)][int(i)] if 0 <= i < 5 else (v, p, q)


def rgb_to_hsl(c):
  cmax, cmin = max(c), min(c)
  l = min(1.0, (cmax + cmin) / 2.0)
  if cmax == cmin:
    return (0.0, 0.0, l)
  d = cmax - cmin
  s = d / (2.0 - cmax - cmin) if l > 0.5 else d / (cmax + cmin)
  if cmax == c[0]:
    h = (c[1] - c[2]) / d + (6.0 if c[1] < c[2] else 0.0)
  elif cmax == c[1]:
    h = (c[2] - c[0]) / d + 2.0
  else:
    h = (c[0] - c[1]) / d + 4.0
  return (h / 6.0, s, l)


def hsl_to_rgb(c):
  h, s, l = c

  def cl(x):
    return min(max(x, 0.0), 1.0)

  nr, ng, nb = cl(abs(h * 6 - 3) - 1), cl(2 - abs(h * 6 - 2)), cl(2 - abs(h * 6 - 4))
  ch = (1 - abs(2 * l - 1)) * s
  return ((nr - 0.5) * ch + l, (ng - 0.5) * ch + l, (nb - 0.5) * ch + l)


def mix_blend(blend, t, a, b):
  a, b = np.asarray(a, float), np.asarray(b, float)
  tm = 1.0 - t

  def lerp(x, y):
    return (1 - t) * x + t * y

  if blend == 0:
    return lerp(a, b)
  if blend == 1:
    return lerp(a, a + b)
  if blend == 2:
    return lerp(a, a * b)
  if blend == 3:
    return lerp(a, a - b)
  if blend == 4:
    return 1.0 - (tm + t * (1.0 - b)) * (1.0 - a)
  if blend == 5:
    return np.where(b != 0.0, tm * a + t * a / np.where(b != 0.0, b, 1.0), a)
  if blend == 6:
    return lerp(a, np.abs(a - b))
  if blend == 7:
    return lerp(a, np.minimum(a, b))
  if blend == 8:
    return lerp(a, np.maximum(a, b))
  if blend == 9:
    return np.where(a < 0.5, a * (tm + 2.0 * t * b), 1.0 - (tm + 2.0 * t * (1.0 - b)) * (1.0 - a))
  if blend == 10:
    out = a.copy()
    for i in range(3):
      if a[i] != 0.0:
        tmp = 1.0 - t * b[i]
        out[i] = 1.0 if tmp <= 0.0 else min(a[i] / tmp, 1.0)
    return out
  if blend == 11:
    out = a.copy()
    for i in range(3):
      tmp = tm + t * b[i]
      out[i] = 0.0 if tmp <= 0.0 else min(max(1.0 - (1.0 - a[i]) / tmp, 0.0), 1.0)
    return out
  hsv_a, hsv_b = _rgb_to_hsv_cycles(list(a)), _rgb_to_hsv_cycles(list(b))
  if blend == 12:
    return lerp(a, np.asarray(hsv_to_rgb((hsv_b[0], hsv_a[1], hsv_a[2])))) if hsv_b[1] != 0.0 else a
  if blend == 13:
    return np.asarray(hsv_to_rgb((hsv_a[0], tm * hsv_a[1] + t * hsv_b[1], hsv_a[2]))) if hsv_a[1] != 0.0 else a
  if blend == 14:
    return np.asarray(hsv_to_rgb((hsv_a[0], hsv_a[1], tm * hsv_a[2] + t * hsv_b[2])))
  if blend == 15:
    return lerp(a, np.asarray(hsv_to_rgb((hsv_b[0], hsv_b[1], hsv_a[2])))) if hsv_b[1] != 0.0 else a
  if blend == 16:
    scr = 1.0 - (1.0 - b) * (1.0 - a)
    return tm * a + t * ((1.0 - a) * b * a + a * scr)
  if blend == 17:
    return a + t * (2.0 * b - 1.0)
  return np.maximum(lerp(a, a + b - 2.0 * a * b), 0.0)


def color_band(stops, ipo, color_mode, hue, x):
  """Blender's color-band evaluation: stops = [(position, (r, g, b, a)), ...] sorted by position."""
  tot = len(stops)
  ipo = ipo if color_mode == 0 else 0
  if tot == 1:
    return np.asarray(stops[0][1], float)
  if x <= stops[0][0] and ipo in (0, 1, 4):
    return np.asarray(stops[0][1], float)
  a = next((i for i, (p, _) in enumerate(stops) if p > x), tot)
  if a == tot:
    p2, c2 = stops[a - 1]
    p1, c1 = 1.0, c2
  elif a == 0:
    p1, c1 = stops[0]
    p2, c2 = 0.0, c1
  else:
    p1, c1 = stops[a]
    p2, c2 = stops[a - 1]
  c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
  if (a == tot and ipo in (0, 1, 4)) or ipo == 4:
    return c2
  fac = (x - p1) / (p2 - p1) if p2 != p1 else (0.0 if a != tot else 1.0)
  if ipo in (2, 3):
    c0 = c1 if a >= tot - 1 else np.asarray(stops[a + 1][1], float)
    c3 = c2 if a < 2 else np.asarray(stops[a - 2][1], float)
    t = min(max(fac, 0.0), 1.0)
    t2, t3 = t * t, t * t * t
    if ipo == 3:
      fc = 0.71
      w = [
        -fc * t3 + 2 * fc * t2 - fc * t,
        (2 - fc) * t3 + (fc - 3) * t2 + 1,
        (fc - 2) * t3 + (3 - 2 * fc) * t2 + fc * t,
        fc * t3 - fc * t2,
      ]
    else:
      w = [-t3 / 6 + t2 / 2 - t / 2 + 1 / 6, t3 / 2 - t2 + 2 / 3, -t3 / 2 + t2 / 2 + t / 2 + 1 / 6, t3 / 6]
    return np.clip(w[3] * c3 + w[2] * c2 + w[1] * c1 + w[0] * c0, 0.0, 1.0)
  if ipo == 1:
    fac = 3 * fac * fac - 2 * fac**3
  mf = 1.0 - fac
  if color_mode in (1, 2):
    to, back = (_rgb_to_hsv_cycles, hsv_to_rgb) if color_mode == 1 else (rgb_to_hsl, hsl_to_rgb)
    h1, h2 = to(list(c1[:3])), to(list(c2[:3]))
    hh = (_hue_interp(hue, mf, fac, h1[0], h2[0]), mf * h1[1] + fac * h2[1], mf * h1[2] + fac * h2[2])
    return np.asarray([*back(hh), mf * c1[3] + fac * c2[3]], float)
  return mf * c1 + fac * c2


def _hue_interp(kind, mf, f, h1, h2):
  def mod(h):
    return h if h < 1.0 else h - 1.0

  h1, h2 = mod(h1), mod(h2)
  mode = 0
  if kind == 0:
    mode = 1 if h1 < h2 and h2 - h1 > 0.5 else 2 if h1 > h2 and h2 - h1 < -0.5 else 0
  elif kind == 1:
    mode = 1 if h1 == h2 or (h1 < h2 and h2 - h1 < 0.5) else 2 if h1 > h2 and h2 - h1 > -0.5 else 0
  elif kind == 3:
    mode = 2 if h1 > h2 else 0
  else:
    mode = 1 if h1 < h2 else 0
  if mode == 0:
    return mf * h1 + f * h2
  if mode == 1:
    return mod(mf * (h1 + 1.0) + f * h2)
  return mod(mf * h1 + f * (h2 + 1.0))


def wave(kind, bands, rings, profile, p, distortion, detail, dscale, drough, phase):
  p = [(x + 0.000001) * 0.999999 for x in p]
  if kind == 0:
    n = [p[0] * 20.0, p[1] * 20.0, p[2] * 20.0, (p[0] + p[1] + p[2]) * 10.0][bands]
  else:
    rp = [[0.0, p[1], p[2]], [p[0], 0.0, p[2]], [p[0], p[1], 0.0], p][rings]
    n = math.sqrt(sum(x * x for x in rp)) * 20.0
  n += phase
  if distortion != 0.0:
    n += distortion * (fbm(_scale(p, dscale), detail, drough, 2.0, True) * 2.0 - 1.0)
  if profile == 0:
    return 0.5 + 0.5 * math.sin(n - math.pi / 2)
  n /= 2 * math.pi
  return n - math.floor(n) if profile == 1 else abs(n - math.floor(n + 0.5)) * 2.0


def checker(p):
  p = [(x + 0.000001) * 0.999999 for x in p]
  xi, yi, zi = (abs(int(math.floor(x))) for x in p)
  return 1.0 if ((xi % 2) == (yi % 2)) == bool(zi % 2) else 0.0


def gradient(kind, p):
  x, y, z = p
  if kind == 0:
    f = x
  elif kind == 1:
    f = max(x, 0.0) ** 2
  elif kind == 2:
    r = min(max(x, 0.0), 1.0)
    f = 3 * r * r - 2 * r**3
  elif kind == 3:
    f = (x + y) * 0.5
  elif kind == 4:
    f = math.atan2(y, x) / (2 * math.pi) + 0.5
  else:
    r = max(0.999999 - math.sqrt(x * x + y * y + z * z), 0.0)
    f = r * r if kind == 5 else r
  return min(max(f, 0.0), 1.0)


def fresnel(cosi, eta):
  c = abs(cosi)
  g = eta * eta - 1 + c * c
  if g > 0:
    g = math.sqrt(g)
    a = (g - c) / (g + c)
    b = (c * (g + c) - 1) / (c * (g - c) + 1)
    return 0.5 * a * a * (1 + b * b)
  return 1.0


def _unit(v: np.ndarray) -> np.ndarray:
  """`v` normalized, zero for a zero or non-finite vector."""
  n = float(np.linalg.norm(v))
  return v / n if n > 0.0 and math.isfinite(n) else np.zeros(3)


def _normal_to_world(linear: np.ndarray, v: np.ndarray, outward: np.ndarray) -> np.ndarray:
  """Object-space normal `v` through the inverse transpose of `linear` (its cofactor matrix signed
  by the determinant; a singular `linear` turned to `outward`), normalized."""
  a, b, c = linear[:, 0], linear[:, 1], linear[:, 2]
  n = np.cross(b, c) * v[0] + np.cross(c, a) * v[1] + np.cross(a, b) * v[2]
  det = float(a @ np.cross(b, c))
  if abs(det) > 1.0e-12 * np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c):
    n = -n if det < 0.0 else n
  elif n @ outward < 0.0:
    n = -n
  return _unit(n)


def normal_map(space: int, color: np.ndarray, strength: float, options: np.ndarray, point: dict) -> np.ndarray:
  """The Normal Map node (Cycles 5.2's `svm_node_normal_map`): the world normal of the encoded
  `color` in `space` (0 tangent on UV set `options[0]`, 1 object, 2 world, 3 / 4 Blender's object /
  world), green negated with `options[1]`, at `point` (its `n`, `ng`, `incoming`, `object_normal`,
  `tangent0` / `tangent1`, a zero tangent for none, and `object_linear`, the source object's map to
  the world). An `undisplaced_normal` is supplied only for a smooth hit with an original base."""
  c = 2.0 * (np.asarray(color, float)[:3] - 0.5)
  if options[1] != 0.0:
    c[1] = -c[1]
  n_shading = np.asarray(point["n"], float)
  ng = np.asarray(point["ng"], float)
  back = float(ng @ point["incoming"]) < 0.0
  outward = ng
  linear_map = np.asarray(point["object_linear"], float)
  linear = True
  if space == 0:
    t4 = np.asarray(point["tangent1" if options[0] != 0.0 else "tangent0"], float)
    if not np.any(t4):
      return n_shading
    t, sign = t4[:3], t4[3]
    undisplaced = point.get("undisplaced_normal")
    linear = options[2] != 0.0 and undisplaced is not None
    base = np.asarray(undisplaced if linear else point["object_normal"], float)
    if not linear:
      c[:2] *= strength
      c[2] = 1.0 + (c[2] - 1.0) * np.clip(strength, 0.0, 1.0)
    b = sign * np.cross(base, t)
    n = _normal_to_world(linear_map, _unit(c[0] * t + c[1] * b + c[2] * base), outward)
  else:
    if space in (3, 4):
      c = np.array([c[0], -c[1], -c[2]])
    n = _normal_to_world(linear_map, c, outward) if space in (1, 3) else _unit(c)
  if back:
    n = -n
  if linear and strength != 1.0:
    n = _unit(n_shading + (n - n_shading) * max(strength, 0.0))
  if not np.any(n) or not np.all(np.isfinite(n)):
    return n_shading
  return n


def evaluate(
  op: int, sub: int, output: int, option: int, ins: Sequence[np.ndarray], params: np.ndarray, point: dict
) -> np.ndarray:
  """The float64 [4] result of one instruction from its input values (`ins`: each a [4] vector)
  and the shading point `point` (keys as `graph.ShadingPoint`'s fields, numpy arrays)."""
  op = sg.Op(op)
  x = [np.asarray(v, float) for v in ins]
  out = np.zeros(4)
  P = sg.Op
  if op == P.CONST:
    return np.asarray(params[0], float)
  if op in (P.POSITION, P.OBJECT, P.GENERATED, P.CAMERA, P.WINDOW, P.INCOMING):
    key = {
      P.POSITION: "position",
      P.OBJECT: "object_position",
      P.GENERATED: "generated",
      P.CAMERA: "camera",
      P.WINDOW: "window",
      P.INCOMING: "incoming",
    }[op]
    out[:3] = point[key]
    return out
  if op == P.UV:
    out[:2] = point["uv1" if sub == 1 else "uv0"]
    return out
  if op == P.NORMAL:
    n = np.asarray(point["n"], float)
    if sub == 1:
      v = np.asarray(point["object_to_world"], float)[:3, :3].T @ n
      out[:3] = v / np.linalg.norm(v)
    elif sub == 2:
      ng = np.asarray(point["ng"], float)
      out[:3] = -ng if ng @ point["incoming"] < 0.0 else ng
    else:
      out[:3] = n
    return out
  if op == P.REFLECTION:
    n, i = np.asarray(point["n"], float), np.asarray(point["incoming"], float)
    out[:3] = 2.0 * (n @ i) * n - i
    return out
  if op == P.TANGENT:
    out[:3] = point["bitangent" if sub == 1 else "tangent"]
    return out
  if op == P.NORMAL_MAP:
    out[:3] = normal_map(sub, x[0][:3], x[1][0], params[0], point)
    return out
  if op == P.RAY_KIND:
    out[0] = float((int(point["ray_kind"]) >> sub) & 1)
    return out
  if op == P.MAPPING:
    out[:3] = mapping(sub, x[0][:3], x[1][:3], x[2][:3], x[3][:3])
    return out
  if op == P.MATH:
    r = _math(sub, x[0][0], x[1][0], x[2][0])
    out[0] = min(max(r, 0.0), 1.0) if option & sg.OPTION_CLAMP else r
    return out
  if op == P.VECTOR_MATH:
    v, f = vector_math(sub, x[0][:3], x[1][:3], x[2][:3], x[3][0])
    if output == 1:
      out[0] = f
    else:
      out[:3] = v
    return out
  if op == P.SEPARATE:
    c = list(x[0][:3])
    c = c if sub == 0 else _rgb_to_hsv_cycles(c) if sub == 1 else rgb_to_hsl(c)
    out[0] = c[output]
    return out
  if op == P.COMBINE:
    c = [x[0][0], x[1][0], x[2][0]]
    out[:3] = c if sub == 0 else hsv_to_rgb(c) if sub == 1 else hsl_to_rgb(c)
    out[3] = 0.0 if sub == 0 else 1.0
    return out
  if op == P.RAMP:
    stops = [(float(params[2 * k][0]), params[2 * k + 1]) for k in range(len(params) // 2)]
    col = color_band(stops, sub, int(x[1][0]), int(x[2][0]), x[0][0])
    if output == 1:
      out[0] = col[3]
      return out
    return np.asarray(col, float)
  if op == P.MIX_COLOR:
    fac, a, b = x[0], x[1], x[2]
    data_type, non_uniform, cf, cr = int(x[3][0]), x[4][0] != 0.0, x[5][0] != 0.0, x[6][0] != 0.0
    if data_type == 2:
      t = min(max(fac[0], 0.0), 1.0) if cf else fac[0]
      m = mix_blend(sub, t, a[:3], b[:3])
      out[:3] = np.clip(m, 0.0, 1.0) if cr else m
      out[3] = 1.0
    elif data_type == 1:
      t = fac[:3] if non_uniform else np.full(3, fac[0])
      t = np.clip(t, 0.0, 1.0) if cf else t
      out[:3] = a[:3] * (1.0 - t) + b[:3] * t
    else:
      t = min(max(fac[0], 0.0), 1.0) if cf else fac[0]
      out[0] = a[0] * (1.0 - t) + b[0] * t
    return out
  if op == P.NOISE:
    fac, col = noise_texture(
      x[0][:3], x[1][0], x[2][0], x[3][0], x[4][0], x[5][0], x[6][0], x[7][0], x[8][0], sub, int(x[9][0]), x[10][0] != 0.0
    )
    if output == 1:
      out[:3] = col
      out[3] = 1.0
    else:
      out[0] = fac
    return out
  if op == P.WAVE:
    f = wave(
      sub, int(x[7][0]), int(x[8][0]), int(x[9][0]), list(x[0][:3] * x[1][0]), x[2][0], x[3][0], x[4][0], x[5][0], x[6][0]
    )
    return np.array([f, f, f, 1.0]) if output == 0 else np.array([f, 0.0, 0.0, 0.0])
  if op == P.CHECKER:
    f = checker(list(x[0][:3] * x[3][0]))
    if output == 0:
      return x[1] if f == 1.0 else x[2]
    out[0] = f
    return out
  if op == P.GRADIENT:
    f = gradient(sub, list(x[0][:3]))
    return np.array([f, f, f, 1.0]) if output == 0 else np.array([f, 0.0, 0.0, 0.0])
  if op == P.VORONOI:
    r = voronoi_texture(
      x[0][:3],
      x[1][0],
      x[2][0],
      x[3][0],
      x[4][0],
      x[5][0],
      x[6][0],
      x[7][0],
      x[8][0],
      sub,
      int(x[9][0]),
      int(x[10][0]),
      x[11][0] != 0.0,
      output,
    )
    if output == 1:
      out[:3] = r
      out[3] = 1.0
    elif output == 2:
      out[:3] = r
    else:
      out[0] = r
    return out
  if op in (P.LAYER_WEIGHT, P.FRESNEL):
    i, ng = np.asarray(point["incoming"], float), np.asarray(point["ng"], float)
    back = ng @ i < 0.0
    n = x[1][:3]
    if op == P.FRESNEL:
      eta = max(x[0][0], 1e-5)
      out[0] = fresnel(i @ n, 1.0 / eta if back else eta)
      return out
    blend = x[0][0]
    if output == 0:
      eta = max(1.0 - blend, 1e-5)
      out[0] = fresnel(i @ n, eta if back else 1.0 / eta)
      return out
    f = abs(i @ n)
    if blend != 0.5:
      blend = min(max(blend, 0.0), 1.0 - 1e-5)
      blend = 2.0 * blend if blend < 0.5 else 0.5 / (1.0 - blend)
      f = f**blend
    out[0] = 1.0 - f
    return out
  if op == P.DOT:
    out[0] = float(x[0][:3] @ x[1][:3])
    return out
  if op == P.COLOR_TO_SCALAR:
    out[0] = float(x[0][:3] @ np.asarray(params[0][:3], float)) if sub == 0 else float(x[0][:3].mean())
    return out
  if op == P.SPLAT:
    return np.full(4, x[0][0])
  if op == P.CLAMP01:
    return np.clip(x[0], 0.0, 1.0)
  if op == P.ONE_MINUS:
    return 1.0 - x[0]
  if op == P.MUL:
    return x[0] * x[1]
  raise ValueError(f"no reference for {op.name}")
