"""Device evaluation of material node graphs (`raywarp.core.shade.materials.graph`) against an
independent float64 reference (`fixtures/shader_graph_reference.py`): every op, sub-operation and
output socket, random DAGs instruction by instruction, leaf weights and the IMAGE rows.

The device runs in float32: a result may differ from the reference by what the reference itself
changes at inputs moved by float32 rounding (`_spread`). Points next to a discontinuity (a floor, a
comparison, a cell border of a noise), where that change is a jump, are counted, not compared.
Fractal Noise sums float32 octaves whose distortion feeds a noise back into its own coordinates,
so its rounding grows inside the op: it is held to `_NOISE_TOL` here, its acceptance being a
comparison with Blender's own float32 evaluation."""

from __future__ import annotations

import collections
import math

import numpy as np
import pytest
import warp as wp
from fixtures import graph_device as gd
from fixtures import shader_graph_reference as ref

from raywarp.core.shade.materials import graph
from raywarp.scene.model import shader_graph as sg
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, GraphProgram, Op

# The comparison: |device - reference| <= _TOL x max(1, |reference|) + the reference's change at
# inputs moved by _ROUNDING (relative and absolute: float32 rounding over a chain of operations).
_TOL = 1.0e-5
_NOISE_TOL = 2.0e-4
_ROUNDING = 1.0e-6
# A change above _JUMP x max(1, |reference|) at inputs moved by _ROUNDING: a discontinuity.
_JUMP = 1.0e-3
# The ops of Cycles' stack machine are not in the reference (`test_svm_value_programs.py`).
_REFERENCE_OPS = tuple(op for op in Op if op < Op.MAP_RANGE)
_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]

pytestmark = pytest.mark.slow  # the interpreter kernel takes minutes to compile on the CPU


@wp.kernel
def _run_roots(
  tables: graph.GraphTables,
  points: wp.array1d[graph.ShadingPoint],
  lane_root: wp.array1d[wp.int32],
  scratch: wp.array3d[wp.vec4],
  out: wp.array2d[wp.vec4],
):
  lane = wp.tid()
  graph.eval_graph(tables, lane_root[lane], points[lane], lane, scratch)
  for k in range(out.shape[1]):
    out[lane, k] = scratch[0, k, lane]


@wp.kernel
def _leaves(
  tables: graph.GraphTables,
  points: wp.array1d[graph.ShadingPoint],
  mat_id: int,
  scratch: wp.array3d[wp.vec4],
  out: wp.array2d[wp.vec3],
):
  lane = wp.tid()
  graph.eval_graph(tables, mat_id, points[lane], lane, scratch)
  for k in range(graph.leaf_count(tables, mat_id)):
    leaf, base, w = graph.graph_leaf(tables, mat_id, k, lane, scratch)
    out[lane, k] = wp.vec3(float(leaf), float(base), w)


def _run_many(programs: list[GraphProgram], points: list[graph.ShadingPoint], device: str) -> list[np.ndarray]:
  """Registers of program i at point i (each program one root, unique registers)."""
  scene = sg.concatenate_rows([(p, 0) for p in programs])
  nreg = max(scene.max_registers, 1)
  t = gd.tables(scene, device)
  pts = wp.array(points, dtype=graph.ShadingPoint, device=device)
  roots = wp.array(np.arange(len(programs), dtype=np.int32), dtype=wp.int32, device=device)
  scratch = wp.zeros((graph.NPAGES, nreg, len(points)), dtype=wp.vec4, device=device)
  out = wp.zeros((len(points), nreg), dtype=wp.vec4, device=device)
  wp.launch(_run_roots, dim=len(points), inputs=[t, pts, roots, scratch, out], device=device)
  host = out.numpy().astype(np.float64)
  return [host[i, : int(p.roots[0, sg.ROOT_REGISTERS])] for i, p in enumerate(programs)]


def _point_dict(p: graph.ShadingPoint) -> dict[str, np.ndarray]:
  names = ("position", "object_position", "generated", "ng", "n", "tangent", "bitangent", "incoming", "camera", "window")
  d: dict[str, np.ndarray] = {k: np.array(getattr(p, k), np.float64) for k in names}
  d["uv0"], d["uv1"] = np.array(p.uv0, np.float64), np.array(p.uv1, np.float64)
  d["object_to_world"] = np.array(p.object_to_world, np.float64).reshape(4, 4)
  d["ray_kind"] = np.array(p.ray_kind)
  d["object_normal"] = np.array(p.object_normal, np.float64)
  d["tangent0"], d["tangent1"] = np.array(p.tangent0, np.float64), np.array(p.tangent1, np.float64)
  d["object_linear"] = np.array(p.object_linear, np.float64).reshape(3, 3)
  return d


def _random_point(rng: np.random.Generator) -> graph.ShadingPoint:
  def unit() -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)

  n = unit()
  incoming = unit()
  return gd.point(
    position=rng.uniform(-3, 3, 3),
    object_position=rng.uniform(-2, 2, 3),
    generated=rng.uniform(0, 1, 3),
    n=n,
    ng=unit(),
    incoming=incoming,
    uv0=rng.uniform(-1, 2, 2),
    uv1=rng.uniform(-1, 2, 2),
    camera=rng.uniform(-2, 2, 3),
    window=(*rng.uniform(0, 1, 2), 0.0),
    tangent=unit(),
    bitangent=unit(),
    ray_kind=int(rng.integers(0, 128)),
    # A Normal Map's object-space frame: interpolated corner values (neither unit nor orthogonal),
    # a zero tangent (none) now and then, a stretched, sheared or mirrored source object's map.
    object_normal=unit() * rng.uniform(0.8, 1.0),
    tangent0=(*rng.normal(size=3), rng.choice([-1.0, 1.0])) if rng.uniform() < 0.8 else (0.0, 0.0, 0.0, 0.0),
    tangent1=(*rng.normal(size=3), rng.choice([-1.0, 1.0])) if rng.uniform() < 0.8 else (0.0, 0.0, 0.0, 0.0),
    object_linear=rng.uniform(-1.5, 1.5, (3, 3)),
  )


def _tol(op: Op) -> float:
  return _NOISE_TOL if op == Op.NOISE else _TOL


def _close(dev: np.ndarray, want: np.ndarray, width: int, spread: np.ndarray | None = None, tol: float = _TOL) -> bool:
  d, w = dev[:width], want[:width]
  slack = 0.0 if spread is None else spread[:width]
  return bool(np.all(np.abs(d - w) <= tol * np.maximum(1.0, np.abs(w)) + slack))


# Inputs -----------------------------------------------------------------------------------------


def _ramp_params(rng: np.random.Generator) -> np.ndarray:
  k = int(rng.integers(1, 5))
  pos = np.sort(rng.uniform(0, 1, k))
  rows = []
  for x in pos:
    rows += [(x, 0, 0, 0), (*rng.uniform(0, 1, 3), rng.uniform(0, 1))]
  return np.asarray(rows, np.float32)


def _inputs(op: Op, sub: int, rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray]:
  """Random values of `op`'s inputs (each a float32 [4]: its fixed inputs, then its enums and
  flags) and its param rows."""
  sig = sg.SIGNATURES[op]

  def v(lo: float, hi: float, width: int = 3) -> np.ndarray:
    out = np.zeros(4, np.float32)
    out[:width] = rng.uniform(lo, hi, width)
    return out

  def s(x: float) -> np.ndarray:
    return np.array([x, 0, 0, 0], np.float32)

  def enum(table: str) -> np.ndarray:
    return s(float(rng.choice(list(sg.ENUMS[table].values()))))

  params = np.zeros((max(sig.params, 0), 4), np.float32)
  if op == Op.MAPPING:
    ins = [v(-2, 2), v(-1, 1), v(-math.pi, math.pi), v(0.3, 2.5)]
  elif op == Op.MATH:
    ins = [v(-3, 3, 1), v(-3, 3, 1), v(-3, 3, 1)]
  elif op == Op.VECTOR_MATH:
    ins = [v(-3, 3), v(-3, 3), v(-3, 3), v(-2, 2, 1)]
  elif op in (Op.SEPARATE, Op.COLOR_TO_SCALAR):
    ins = [v(0, 1.5)]
    if op == Op.COLOR_TO_SCALAR:
      params = np.array([[0.2126, 0.7152, 0.0722, 0.0]], np.float32)
  elif op == Op.COMBINE:
    ins = [v(0, 1, 1), v(0, 1, 1), v(0, 1, 1)]
  elif op == Op.RAMP:
    ins = [v(-0.2, 1.2, 1), enum("color_ramp.color_mode"), enum("color_ramp.hue_interpolation")]
    params = _ramp_params(rng)
  elif op == Op.MIX_COLOR:
    ins = [
      v(-0.2, 1.2, 3),
      v(0, 1.2, 4),
      v(0, 1.2, 4),
      enum("mix.data_type"),
      enum("mix.factor_mode"),
      s(float(rng.integers(2))),
      s(float(rng.integers(2))),
    ]
  elif op == Op.NOISE:
    ins = [v(-3, 3), v(-3, 3, 1), v(0.5, 4, 1), v(0, 3, 1), v(0, 1, 1), v(1.5, 3, 1), v(0, 1, 1), v(0.5, 1.5, 1), v(0, 1, 1)]
    ins += [enum("noise.noise_dimensions"), s(float(rng.integers(2)))]
  elif op == Op.WAVE:
    ins = [v(-2, 2), v(0.5, 3, 1), v(0, 2, 1), v(0, 3, 1), v(0.5, 2, 1), v(0, 1, 1), v(-1, 1, 1)]
    ins += [enum("wave.bands_direction"), enum("wave.rings_direction"), enum("wave.wave_profile")]
  elif op == Op.CHECKER:
    ins = [v(-2, 2), v(0, 1, 4), v(0, 1, 4), v(0.5, 4, 1)]
  elif op == Op.GRADIENT:
    ins = [v(-1.2, 1.2)]
  elif op == Op.VORONOI:
    ins = [v(-3, 3), v(-3, 3, 1), v(0.5, 4, 1), v(0, 3, 1), v(0, 1, 1), v(1.5, 3, 1), v(0, 1, 1), v(0.5, 3, 1), v(0, 1, 1)]
    ins += [enum("voronoi.voronoi_dimensions"), enum("voronoi.distance"), s(float(rng.integers(2)))]
  elif op in (Op.LAYER_WEIGHT, Op.FRESNEL):
    n = rng.normal(size=3)
    ins = [v(0, 1, 1) if op == Op.LAYER_WEIGHT else v(1.0, 2.5, 1), np.array([*(n / np.linalg.norm(n)), 0.0], np.float32)]
  elif op == Op.DOT:
    ins = [v(-2, 2), v(-2, 2)]
  elif op in (Op.SPLAT, Op.CLAMP01, Op.ONE_MINUS):
    ins = [v(-0.5, 1.5, 4)]
  elif op == Op.MUL:
    ins = [v(-2, 2, 4), v(-2, 2, 4)]
  elif op == Op.NORMAL_MAP:  # a color, a strength around [0, 1]; the UV set and inverted green
    ins = [v(0, 1, 4), s(float(rng.choice([-0.5, 0.0, 0.4, 1.0, 2.0])))]
    params[0] = (float(rng.integers(2)), float(rng.integers(2)), 0.0, 0.0)
  else:
    raise AssertionError(op)
  assert len(ins) == sig.nargs, op
  return ins, params


def _single_op(op: Op, sub: int, output: int, ins: list[np.ndarray], params: np.ndarray, option: int = 0) -> GraphProgram:
  """CONST instructions for `ins`, then the op writing register len(ins)."""
  n = len(ins)
  code = np.zeros((n + 1, 8), np.int32)
  for i in range(n):
    code[i] = [Op.CONST, 4, i, 0, 0, i, 1, 0]
  width = 4
  code[n] = [op, width, n, 0, n, n, len(params), sg.mode(sub, output, option)]
  return GraphProgram(
    code=code,
    args=np.arange(n, dtype=np.int32),
    params=np.ascontiguousarray(
      np.concatenate([np.asarray(ins, np.float32).reshape(-1, 4), params.reshape(-1, 4)]), np.float32
    ),
    roots=np.array([[0, n + 1, n + 1, 0, 0, 0, 0, -1]], np.int32),
    leaves=np.zeros((0, 4), np.int32),
    weights=np.zeros((0, 4), np.int32),
    bindings=np.zeros((0, 4), np.int32),
  )


def _spread(
  op: Op,
  sub: int,
  output: int,
  option: int,
  ins: list[np.ndarray],
  params: np.ndarray,
  point: dict,
  want: np.ndarray,
  rng: np.random.Generator,
) -> np.ndarray:
  """The largest change of the reference, per channel, at inputs moved by _ROUNDING (enum and
  flag inputs stay)."""
  worst = np.zeros(4)
  for _ in range(4):
    moved = [
      x.astype(np.float64) * (1.0 + rng.uniform(-_ROUNDING, _ROUNDING, 4)) + rng.uniform(-_ROUNDING, _ROUNDING, 4) for x in ins
    ]
    for k, x in enumerate(ins):
      if k >= len(sg.SIGNATURES[op].inputs):
        moved[k] = x.astype(np.float64)
    got = ref.evaluate(op, sub, output, option, moved, params.astype(np.float64), point)
    worst = np.maximum(worst, np.abs(got - want))
  return worst


def _jump(spread: np.ndarray, want: np.ndarray) -> bool:
  return bool(np.any(spread > _JUMP * np.maximum(1.0, np.abs(want))))


def _outputs(op: Op, sub: int) -> tuple[int, ...]:
  """The output sockets `op` shows for sub-operation `sub`."""
  return sg.SUB_OUTPUTS.get(op, {}).get(sub, tuple(range(len(sg.SIGNATURES[op].outputs))))


def _summary(bad: list[tuple]) -> str:
  """Mismatches by (op, sub-operation, output): their count, the worst error over its bound."""
  groups: dict[tuple, list[float]] = collections.defaultdict(list)
  for name, sub, out, ratio, *_ in bad:
    groups[name, sub, out].append(ratio)
  return "; ".join(f"{k}: {len(v)} (worst {max(v):.3g}x)" for k, v in sorted(groups.items()))


def _ratio(got: np.ndarray, want: np.ndarray, spread: np.ndarray, tol: float = _TOL) -> float:
  return float(np.max(np.abs(got - want) / (tol * np.maximum(1.0, np.abs(want)) + spread)))


def _cases(rng: np.random.Generator, per: int) -> list[tuple[Op, int, int, int, list[np.ndarray], np.ndarray]]:
  cases = []
  for op in _REFERENCE_OPS:
    sig = sg.SIGNATURES[op]
    if not sig.inputs or op in (Op.CONST, Op.IMAGE):
      continue
    subs = list(sg.ENUMS[sig.sub].values()) if sig.sub is not None else [0]
    for sub in subs:
      for output in _outputs(op, sub):
        for _ in range(per):
          ins, params = _inputs(op, sub, rng)
          option = sg.OPTION_CLAMP if op == Op.MATH and rng.integers(2) else 0
          cases.append((op, sub, output, option, ins, params))
  return cases


@pytest.mark.parametrize("device", _DEVICES)
def test_every_op_matches_the_reference(device: str) -> None:
  rng = np.random.default_rng(7)
  cases = _cases(rng, per=24)
  programs = [_single_op(op, sub, out, ins, params, option) for op, sub, out, option, ins, params in cases]
  points = [_random_point(rng) for _ in cases]
  results = _run_many(programs, points, device)
  bad, skipped = [], 0
  for (op, sub, out, option, ins, params), regs, p in zip(cases, results, points, strict=True):
    pd = _point_dict(p)
    want = ref.evaluate(op, sub, out, option, [x.astype(np.float64) for x in ins], params.astype(np.float64), pd)
    got = regs[len(ins)]
    if _close(got, want, 4, tol=_tol(op)):
      continue
    spread = _spread(op, sub, out, option, ins, params, pd, want, rng)
    if _jump(spread, want):
      skipped += 1
      continue
    if _close(got, want, 4, spread, _tol(op)):
      continue
    ratio = _ratio(got[:4], want[:4], spread[:4], _tol(op))
    bad.append((op.name, sub, out, ratio, got.tolist(), want.tolist(), [x.tolist() for x in ins]))
  assert not bad, (
    f"{len(bad)} of {len(cases)} mismatches: {_summary(bad)} (first: {bad[:2]}); {skipped} next to discontinuities"
  )
  assert skipped < 0.05 * len(cases)


@pytest.mark.parametrize("device", _DEVICES)
def test_context_ops_read_the_shading_point(device: str) -> None:
  rng = np.random.default_rng(3)
  cases = []
  for op in sorted(op for op in sg.CONTEXT_OPS & set(_REFERENCE_OPS) if not sg.SIGNATURES[op].inputs):
    sig = sg.SIGNATURES[op]
    subs = list(sg.ENUMS[sig.sub].values()) if sig.sub is not None else ([0, 1] if op == Op.UV else [0])
    cases += [(op, sub) for sub in subs for _ in range(8)]
  programs = [_single_op(op, sub, 0, [], np.zeros((0, 4), np.float32)) for op, sub in cases]
  points = [_random_point(rng) for _ in cases]
  results = _run_many(programs, points, device)
  for (op, sub), regs, p in zip(cases, results, points, strict=True):
    want = ref.evaluate(op, sub, 0, 0, [], np.zeros((0, 4)), _point_dict(p))
    assert _close(regs[0], want, 4), (op.name, sub, regs[0], want)


def _random_dag(rng: np.random.Generator) -> GraphProgram:
  """A random DAG over context inputs: every value op, with links between them."""
  b = GraphBuilder()
  pool = [b.node(op, [], sub=0) for op in (Op.POSITION, Op.OBJECT, Op.GENERATED, Op.CAMERA, Op.INCOMING, Op.NORMAL)]
  pool.append(b.node(Op.UV, [], sub=1))
  ops = [op for op in _REFERENCE_OPS if op not in sg.CONTEXT_OPS and op not in (Op.CONST, Op.IMAGE, Op.RAMP)]
  for _ in range(40):
    op = Op(rng.choice(ops))
    sig = sg.SIGNATURES[op]
    sub = int(rng.choice(list(sg.ENUMS[sig.sub].values()))) if sig.sub is not None else 0
    vals, params = _inputs(op, sub, rng)
    inputs = []
    for k, (_, width) in enumerate(sig.inputs):
      if rng.uniform() < 0.5:
        src = pool[int(rng.integers(len(pool)))]
        # Scalars from a link: a scaled component (keeps noise and Voronoi arguments sane).
        if width == 1 and op in (Op.NOISE, Op.VORONOI, Op.WAVE) and k > 1:
          src = b.const(float(vals[k][0]))
        inputs.append(src)
      else:
        inputs.append(b.const(vals[k][:width] if width > 1 else float(vals[k][0]), width))
    enums = [int(x[0]) for x in vals[len(sig.inputs) : len(sig.inputs) + len(sig.enums)]]
    flags = [bool(x[0]) for x in vals[len(sig.inputs) + len(sig.enums) :]]
    output = int(rng.choice(_outputs(op, sub)))
    pool.append(b.node(op, inputs, sub=sub, output=output, enums=enums, flags=flags, params=params if sig.params else None))
  return b.build(b.leaf(0, {Binding.BASE_COLOR: pool[-1], Binding.ROUGHNESS: pool[-2], Binding.EMISSION: pool[-3]}))


@pytest.mark.parametrize("device", _DEVICES)
def test_random_dags_instruction_by_instruction(device: str) -> None:
  rng = np.random.default_rng(11)
  programs = [gd.unique_registers(_random_dag(rng)) for _ in range(160)]
  points = [_random_point(rng) for _ in programs]
  results = _run_many(programs, points, device)
  checked = skipped = 0
  bad = []
  for prog, regs, p in zip(programs, results, points, strict=True):
    pd = _point_dict(p)
    for i, row in enumerate(prog.code):
      op, _, _, a0, na, p0, npar, word = row.tolist()
      if op == Op.CONST:
        continue
      sub, out, option = sg.mode_fields(word)
      ins = [regs[r] for r in prog.args[a0 : a0 + na].tolist()]
      params = prog.params[p0 : p0 + npar].astype(np.float64)
      want = ref.evaluate(Op(op), sub, out, option, ins, params, pd)
      checked += 1
      tol = _tol(Op(op))
      if _close(regs[i], want, 4, tol=tol):
        continue
      spread = _spread(Op(op), sub, out, option, ins, params, pd, want, rng)
      if _jump(spread, want):
        skipped += 1
      elif not _close(regs[i], want, 4, spread, tol):
        bad.append((Op(op).name, sub, out, _ratio(regs[i][:4], want[:4], spread[:4], tol), regs[i].tolist(), want.tolist()))
  assert not bad, f"{len(bad)} of {checked} mismatches: {_summary(bad)} (first: {bad[:2]})"
  assert checked > 1000 and skipped < 0.05 * checked


@pytest.mark.parametrize("device", _DEVICES)
def test_leaf_weights_follow_the_shader_tree(device: str) -> None:
  b = GraphBuilder()
  x = b.node(Op.SEPARATE, [b.node(Op.WINDOW, [])], output=0)
  y = b.node(Op.SEPARATE, [b.node(Op.WINDOW, [])], output=1)
  top = b.mix(x, b.add(b.leaf(1), b.mix(y, b.leaf(2), b.leaf(3))), b.leaf(4))
  prog = sg.concatenate({0: b.build(top)}, 5)
  rng = np.random.default_rng(5)
  wins = rng.uniform(-0.3, 1.3, (64, 2))
  points = [gd.point(window=(u, v, 0.0)) for u, v in wins]
  t = gd.tables(prog, device)
  scratch = wp.zeros((graph.NPAGES, prog.max_registers, len(points)), dtype=wp.vec4, device=device)
  out = wp.zeros((len(points), 4), dtype=wp.vec3, device=device)
  wp.launch(
    _leaves,
    dim=len(points),
    inputs=[t, wp.array(points, dtype=graph.ShadingPoint, device=device), 0, scratch, out],
    device=device,
  )
  got = out.numpy()
  fx, fy = np.clip(wins[:, 0], 0, 1), np.clip(wins[:, 1], 0, 1)
  want = np.stack([1 - fx, (1 - fx) * (1 - fy), (1 - fx) * fy, fx], axis=1)
  np.testing.assert_allclose(got[:, :, 2], want, atol=1e-6)
  np.testing.assert_array_equal(got[0, :, 1], [1, 2, 3, 4])
  # A material without a graph is its own single leaf of weight 1.
  out1 = wp.zeros((len(points), 4), dtype=wp.vec3, device=device)
  wp.launch(
    _leaves,
    dim=len(points),
    inputs=[t, wp.array(points, dtype=graph.ShadingPoint, device=device), 2, scratch, out1],
    device=device,
  )
  np.testing.assert_array_equal(out1.numpy()[:, 0], np.tile([-1.0, 2.0, 1.0], (len(points), 1)))


def _texture(texels: np.ndarray, device: str, address: wp.TextureAddressMode = wp.TextureAddressMode.WRAP) -> wp.Texture2D:
  return wp.Texture2D(
    texels.astype(np.float32),
    filter_mode=wp.TextureFilterMode.LINEAR,
    address_mode=address,
    normalized_coords=True,
    device=device,
  )


@pytest.mark.parametrize("device", _DEVICES)
def test_image_rows_sample_their_own_textures(device: str) -> None:
  rng = np.random.default_rng(9)
  a = rng.uniform(0, 1, (8, 8, 4)).astype(np.float32)
  c = rng.uniform(0, 1, (4, 4, 4)).astype(np.float32)
  b = GraphBuilder()
  uv0, uv1 = b.node(Op.UV, [], sub=0), b.node(Op.UV, [], sub=1)
  color = b.image(uv0, texture=0, uv_set=0, output=0)
  alpha = b.image(uv0, texture=0, uv_set=0, output=1)
  other = b.image(uv1, texture=1, uv_set=1, output=0)
  prog = b.build(b.leaf(0, {Binding.BASE_COLOR: color, Binding.ROUGHNESS: alpha, Binding.EMISSION: other}))
  # Texel centers: bilinear filtering returns the texel itself.
  texel = [(1, 2), (5, 6), (7, 0)]
  points = [gd.point(uv0=((i + 0.5) / 8, (j + 0.5) / 8), uv1=((i % 4 + 0.5) / 4, (j % 4 + 0.5) / 4)) for i, j in texel]
  textures = [_texture(a, device), _texture(c, device)]  # alive until the launch is read back
  t = gd.tables(prog, device, textures)
  pts = wp.array(points, dtype=graph.ShadingPoint, device=device)
  scratch = wp.zeros((graph.NPAGES, prog.max_registers, len(points)), dtype=wp.vec4, device=device)
  out = wp.zeros((len(points), prog.max_registers), dtype=wp.vec4, device=device)
  wp.launch(
    _run_roots,
    dim=len(points),
    inputs=[t, pts, wp.zeros(len(points), dtype=wp.int32, device=device), scratch, out],
    device=device,
  )
  regs = out.numpy()
  rows = {Binding(s): r for s, r, _, _ in prog.bindings.tolist() if s != Binding.IMAGE}
  for k, (i, j) in enumerate(texel):
    np.testing.assert_allclose(regs[k, rows[Binding.BASE_COLOR]], a[j, i], atol=1e-5)
    np.testing.assert_allclose(regs[k, rows[Binding.ROUGHNESS], 0], a[j, i, 3], atol=1e-5)
    np.testing.assert_allclose(regs[k, rows[Binding.EMISSION]], c[j % 4, i % 4], atol=1e-5)


def _cycles_image(texels: np.ndarray, uv: np.ndarray, *, kind: str, extension: str, unassociate: bool, srgb: bool) -> np.ndarray:
  """Cycles' `svm_image_texture` of (h, w, 4) `texels` at `uv`, every texel read apart."""
  h, w = texels.shape[:2]

  def read(ix: int, iy: int) -> np.ndarray:
    if extension == "CLIP" and not (0 <= ix < w and 0 <= iy < h):
      return np.zeros(4)
    if extension == "EXTEND":
      ix, iy = min(max(ix, 0), w - 1), min(max(iy, 0), h - 1)
    if extension == "MIRROR":
      ix, iy = (m if (m := i % (2 * n)) < n else 2 * n - 1 - m for i, n in ((ix, w), (iy, h)))
    return texels[iy % h, ix % w].astype(np.float64)

  def weights(t: float) -> list[float]:
    if kind == "Linear":
      return [0.0, 1.0 - t, t, 0.0]
    return [(1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6]

  out = np.empty((len(uv), 4))
  for k, (u, v) in enumerate(uv):
    if kind == "Closest":
      r = read(math.floor(u * w), math.floor(v * h))
    else:
      x, y = u * w - 0.5, v * h - 0.5
      ix, iy = math.floor(x), math.floor(y)
      wx, wy = weights(x - ix), weights(y - iy)
      r = sum(wx[i] * wy[j] * read(ix + i - 1, iy + j - 1) for i in range(4) for j in range(4))
    color, alpha = r[:3], r[3]
    if unassociate and alpha != 0.0:
      color = color / alpha
    if srgb:
      color = np.where(color < 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    out[k] = *color, alpha
  return out


@pytest.mark.parametrize("device", _DEVICES)
def test_image_sampling_is_cycles(device: str) -> None:
  rng = np.random.default_rng(4)
  texels = rng.uniform(0.0, 1.0, (6, 9, 4)).astype(np.float32)
  uv = rng.uniform(-1.6, 2.6, (96, 2))
  modes = wp.TextureAddressMode
  address = {"REPEAT": modes.WRAP, "EXTEND": modes.CLAMP, "CLIP": modes.BORDER, "MIRROR": modes.MIRROR}
  textures = [_texture(texels, device, address[name]) for name in address]
  points = [gd.point(uv0=tuple(p)) for p in uv]
  for unassociate, srgb in ((False, False), (True, False), (False, True), (True, True)):
    b = GraphBuilder()
    place = b.node(Op.UV, [], sub=0)
    cases = [(kind, name) for kind in sg.ENUMS["image.interpolation"] for name in address]
    values = [
      b.image(
        place, texture=list(address).index(name), uv_set=0, unassociate_alpha=unassociate, srgb=srgb,
        interpolation=sg.ENUMS["image.interpolation"][kind], extension=sg.ENUMS["image.extension"][name],
      )
      for kind, name in cases
    ]  # fmt: skip
    leaves = [b.leaf(0, {Binding.BASE_COLOR: value}) for value in values]
    root = leaves[0]
    for leaf in leaves[1:]:
      root = b.add(root, leaf)
    prog = gd.unique_registers(b.build(root))
    regs = gd.run(prog, points, device=device, textures=textures)
    for (kind, name), leaf in zip(cases, prog.leaves.tolist(), strict=True):
      got = regs[:, prog.bindings[leaf[sg.LEAF_BINDING], sg.BINDING_REGISTER]]
      want = _cycles_image(texels, uv, kind=kind, extension=name, unassociate=unassociate, srgb=srgb)
      # CUDA filters with 8-bit fractions. A color divided by a small alpha keeps the relative error.
      tol = (1.0e-4 if device == "cpu" else 0.02) * np.maximum(1.0, np.abs(want))
      assert (np.abs(got - want) <= tol).all(), (kind, name, unassociate, srgb, np.abs(got - want).max())
