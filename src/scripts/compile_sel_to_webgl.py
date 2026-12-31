#!/usr/bin/env python3
"""Native `sel2metal` (C++20) & `sel` (`sel.compiler`) Build Driver for Hair Trigger.

Replaces all ad-hoc Python AST walkers and symbolic differentiators with the real
Selection Calculus compilers:
  1. `sel2metal` (`parse`, `ir`, `emit --target wgsl`):
     - Runs `sel2metal`'s native C++20 parser, `lower.cpp`, and `autodiff.cpp` (`'[x]`, `'[z]`)
       to lower `src/sel/hair_trigger_ballistics.sel` into flat 3-address SSA IR and native
       WebGPU WGSL compute shaders (`src/web/shaders/sel2metal-ballistics-wgsl.mjs`).
     - Formats `sel2metal`'s flat SSA forward blocks 1-to-1 into `#version 300 es` WebGL2
       GLSL & JavaScript (`files/avatar/sel_ballistics_webgl.js`) and Python
       (`src/python/textarena/sel_ballistics_compiled.py`).
  2. `python -m sel compile` (`sel.compiler.compile_file`):
     - Compiles `src/sel/hair_trigger_ballistics.sel` into standalone `hair_trigger_sel_program.py`.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
SCRATCH_ROOT = REPO_ROOT.parent


def _discover_sel_python_src() -> Path:
    env_p = os.environ.get("SEL_PYTHON_SRC")
    candidates = [
        Path(env_p) if env_p else None,
        SCRATCH_ROOT / "sel-native" / "src",
        Path.home() / "dev" / "selection-calculus" / "sel" / "src",
    ]
    for c in candidates:
        if c and (c / "sel" / "compiler.py").exists():
            return c
    raise RuntimeError("Could not locate native `sel` compiler repo (`sel/compiler.py`).")


def _discover_sel2metal_bin() -> Path:
    env_b = os.environ.get("SEL2METAL_BIN")
    which_b = shutil.which("sel2metal")
    candidates = [
        Path(env_b) if env_b else None,
        Path(which_b) if which_b else None,
        SCRATCH_ROOT / "sel2metal-native" / "build" / "sel2metal",
        Path.home() / "dev" / "sel2metal" / "build" / "sel2metal",
    ]
    for c in candidates:
        if c and c.exists() and os.access(c, os.X_OK):
            return c
    raise RuntimeError("Could not locate native `sel2metal` C++20 binary.")


SEL_SRC = _discover_sel_python_src()
if str(SEL_SRC) not in sys.path:
    sys.path.insert(0, str(SEL_SRC))

import sel  # noqa: E402
from sel import compiler as sel_compiler  # noqa: E402
from sel import nodes as N  # noqa: E402

_SWE_STEP_ARGS = [
    "hc", "qxc", "qzc", "bc", "hw", "qxw", "qzw", "bw", "he", "qxe", "qze", "be",
    "hs", "qxs", "qzs", "bs", "hn", "qxn", "qzn", "bn", "dt_dx",
]

_SWE2_FACE_ARGS = [
    "hLL", "qnLL", "qtLL", "bLL", "hL", "qnL", "qtL", "bL",
    "hR", "qnR", "qtR", "bR", "hRR", "qnRR", "qtRR", "bRR",
]

FN_SPECS: List[Tuple[str, List[str]]] = [
    ("terrain_seeded", ["x", "z", "seed", "c0", "c1", "c2"]),
    ("terrain_grad_x", ["x", "z", "seed", "c0", "c1", "c2"]),
    ("terrain_grad_z", ["x", "z", "seed", "c0", "c1", "c2"]),
    ("terrain", ["x", "z"]),
    ("water", ["x", "z", "time", "w0", "wz0"]),
    ("water_grad_x", ["x", "z", "time", "w0", "wz0"]),
    ("water_grad_z", ["x", "z", "time", "w0", "wz0"]),
    ("pde_c2", ["depth"]),
    (
        "pde_wave_step",
        [
            "u_c", "u_prev", "u_n", "u_s", "u_e", "u_w",
            "c2_c", "c2_n", "c2_s", "c2_e", "c2_w",
            "inv_dx2", "dt_pde", "damp", "force",
        ],
    ),
    ("wx", ["x", "y", "z", "w0", "wz0", "swirl"]),
    ("wy", ["x", "y", "z", "w0", "wz0", "swirl"]),
    ("wz", ["x", "y", "z", "w0", "wz0", "swirl"]),
    # Shallow-water equations (M0 of src/sel/SHALLOW_WATER_PLAN.md). Visual only; kept out of SEL_GLSL_COMMON.
    ("swe_step_h", _SWE_STEP_ARGS),
    ("swe_step_qx", _SWE_STEP_ARGS),
    ("swe_step_qz", _SWE_STEP_ARGS),
    ("swe_wave_speed", ["h", "qx", "qz"]),
    # Second order (M2): MUSCL face fluxes from 4 cells along the face normal, the cell bed-slope source, the SSP-RK2
    # stage update and the drag/wind-stress step. Same lowering as above; only the argument lists are new.
    ("swe2_face_h", _SWE2_FACE_ARGS),
    ("swe2_face_qn_l", _SWE2_FACE_ARGS),
    ("swe2_face_qn_r", _SWE2_FACE_ARGS),
    ("swe2_face_qt", _SWE2_FACE_ARGS),
    ("swe2_src", ["hm", "bm", "hc", "bc", "hp", "bp"]),
    ("swe2_stage_h", ["h0", "hc", "fe", "fw", "fn", "fs", "dt_dx", "w"]),
    ("swe2_stage_q", ["q0", "qc", "fe", "fw", "fn", "fs", "src", "dt_dx", "w"]),
    ("swe2_drag_q", ["q", "h", "speed", "tau", "dt"]),
]
SWE_FNS = {name for name, _ in FN_SPECS if name.startswith(("swe_", "swe2_"))}


def _fmt_float_glsl(val_s: str) -> str:
    v = float(val_s)
    s = f"{v:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _parse_sel2metal_forward_ssa(ir_text: str, param_names: List[str]) -> Tuple[List[Tuple[str, str, List[str]]], str]:
    """Parse the `; target ... (forward)` SSA block produced by `sel2metal ir`."""
    lines = ir_text.splitlines()
    in_fwd = False
    insns: List[Tuple[str, str, List[str]]] = []
    aliases: Dict[str, str] = {}
    out_reg = ""

    for raw in lines:
        s = raw.strip()
        if s.startswith("; target ") and "(forward)" in s:
            in_fwd = True
            continue
        if not in_fwd:
            continue
        if s.startswith("; target "):
            break
        if s.startswith("outputs:"):
            first_out = s.split(":", 1)[1].split(",")[0].strip().lstrip("%")
            out_reg = aliases.get(first_out, f"r{first_out}")
            break
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*([A-Za-z0-9_]+)(.*)$", s)
        if not m:
            continue
        rid, op, rest = m.group(1), m.group(2), m.group(3).strip()
        if op == "Param":
            aliases[rid] = "__param__"
            continue
        if op == "Slice":
            sm = re.search(r"axis=0,\s*(\d+)\.\.(\d+)", rest)
            if not sm:
                raise RuntimeError(f"Unexpected sel2metal Slice instruction: {s}")
            p_idx = int(sm.group(1))
            aliases[rid] = param_names[p_idx]
            continue
        if op == "Reshape":
            am = re.search(r"%(\d+)", rest)
            if not am:
                raise RuntimeError(f"Unexpected sel2metal Reshape instruction: {s}")
            src_id = am.group(1)
            aliases[rid] = param_names[0] if aliases.get(src_id) == "__param__" else aliases.get(src_id, f"r{src_id}")
            continue
        if op == "Const":
            cm = re.search(r"\[([^\]]+)\]", rest)
            if not cm:
                raise RuntimeError(f"Unexpected sel2metal Const instruction: {s}")
            insns.append((f"r{rid}", "Const", [cm.group(1).strip()]))
            continue
        arg_ids = re.findall(r"%(\d+)", rest)
        mapped = [aliases.get(a, f"r{a}") for a in arg_ids]
        insns.append((f"r{rid}", op, mapped))

    if not out_reg:
        raise RuntimeError("sel2metal forward IR block did not emit an `outputs:` register.")
    return insns, out_reg


def _emit_ssa_fn_glsl(fname: str, params: List[str], insns: List[Tuple[str, str, List[str]]], out_reg: str) -> str:
    sig = ", ".join(f"float {p}" for p in params)
    body: List[str] = []
    for dst, op, args in insns:
        if op == "Const":
            expr = _fmt_float_glsl(args[0])
        elif op == "Add":
            expr = f"{args[0]} + {args[1]}"
        elif op == "Sub":
            expr = f"{args[0]} - {args[1]}"
        elif op == "Mul":
            expr = f"{args[0]} * {args[1]}"
        elif op == "Div":
            expr = f"{args[0]} / {args[1]}"
        elif op == "Neg":
            expr = f"-{args[0]}"
        elif op == "Sin":
            expr = f"sin({args[0]})"
        elif op == "Cos":
            expr = f"cos({args[0]})"
        elif op == "Exp":
            expr = f"exp({args[0]})"
        elif op == "Sqrt":
            expr = f"sqrt({args[0]})"
        elif op == "Abs":
            expr = f"abs({args[0]})"
        elif op == "MaxElem":
            expr = f"max({args[0]}, {args[1]})"
        elif op == "Pow":
            expr = f"({args[0]} * {args[0]})" if args[1] in ("2.0", "2") else f"pow(abs({args[0]}), {args[1]})"
        elif op == "CmpLt":
            body.append(f"  bool {dst} = ({args[0]} < {args[1]});")
            continue
        elif op == "Where":
            expr = f"({args[0]} ? {args[1]} : {args[2]})"
        else:
            raise RuntimeError(f"Unsupported sel2metal SSA op for GLSL: {op}")
        # Optimize integer squaring / cubing emitted by Const [2] / Const [3]
        if op == "Pow":
            expr = f"(({args[0]}) == 0.0 ? 0.0 : ({args[1]} == 2.0 ? ({args[0]} * {args[0]}) : ({args[1]} == 3.0 ? ({args[0]} * {args[0]} * {args[0]}) : pow(abs({args[0]}), {args[1]}))))"
        body.append(f"  float {dst} = {expr};")
    body.append(f"  return {out_reg};")
    return f"float sel_{fname}({sig}) {{\n" + "\n".join(body) + "\n}"


def _emit_ssa_fn_js(fname: str, params: List[str], insns: List[Tuple[str, str, List[str]]], out_reg: str) -> str:
    sig = ", ".join(params)
    consts: Dict[str, float] = {}
    body: List[str] = []
    for dst, op, args in insns:
        if op == "Const":
            v = float(args[0])
            consts[dst] = v
            body.append(f"  const {dst} = {v!r};")
            continue
        if op == "Add":
            expr = f"{args[0]} + {args[1]}"
        elif op == "Sub":
            expr = f"{args[0]} - {args[1]}"
        elif op == "Mul":
            expr = f"{args[0]} * {args[1]}"
        elif op == "Div":
            expr = f"{args[0]} / {args[1]}"
        elif op == "Neg":
            expr = f"-{args[0]}"
        elif op == "Sin":
            expr = f"Math.sin({args[0]})"
        elif op == "Cos":
            expr = f"Math.cos({args[0]})"
        elif op == "Exp":
            expr = f"Math.exp({args[0]})"
        elif op == "Sqrt":
            expr = f"Math.sqrt({args[0]})"
        elif op == "Abs":
            expr = f"Math.abs({args[0]})"
        elif op == "MaxElem":
            expr = f"Math.max({args[0]}, {args[1]})"
        elif op == "Pow":
            exp_v = consts.get(args[1])
            if exp_v == 2.0:
                expr = f"({args[0]} * {args[0]})"
            elif exp_v == 3.0:
                expr = f"({args[0]} * {args[0]} * {args[0]})"
            else:
                expr = f"Math.pow({args[0]}, {args[1]})"
        elif op == "CmpLt":
            expr = f"({args[0]} < {args[1]})"
        elif op == "Where":
            expr = f"({args[0]} ? {args[1]} : {args[2]})"
        else:
            raise RuntimeError(f"Unsupported sel2metal SSA op for JS: {op}")
        body.append(f"  const {dst} = {expr};")
    body.append(f"  return {out_reg};")
    return f"export function sel_{fname}_js({sig}) {{\n" + "\n".join(body) + "\n}"


def _emit_ssa_fn_py(fname: str, params: List[str], insns: List[Tuple[str, str, List[str]]], out_reg: str) -> str:
    sig = ", ".join(f"{p}: float" for p in params)
    consts: Dict[str, float] = {}
    body: List[str] = []
    for dst, op, args in insns:
        if op == "Const":
            v = float(args[0])
            consts[dst] = v
            body.append(f"    {dst} = {v!r}")
            continue
        if op == "Add":
            expr = f"{args[0]} + {args[1]}"
        elif op == "Sub":
            expr = f"{args[0]} - {args[1]}"
        elif op == "Mul":
            expr = f"{args[0]} * {args[1]}"
        elif op == "Div":
            expr = f"{args[0]} / {args[1]}"
        elif op == "Neg":
            expr = f"-{args[0]}"
        elif op == "Sin":
            expr = f"math.sin({args[0]})"
        elif op == "Cos":
            expr = f"math.cos({args[0]})"
        elif op == "Exp":
            expr = f"math.exp({args[0]})"
        elif op == "Sqrt":
            expr = f"math.sqrt({args[0]})"
        elif op == "Abs":
            expr = f"abs({args[0]})"
        elif op == "MaxElem":
            expr = f"max({args[0]}, {args[1]})"
        elif op == "Pow":
            exp_v = consts.get(args[1])
            if exp_v == 2.0:
                expr = f"({args[0]} * {args[0]})"
            elif exp_v == 3.0:
                expr = f"({args[0]} * {args[0]} * {args[0]})"
            else:
                expr = f"({args[0]} ** {args[1]})"
        elif op == "CmpLt":
            expr = f"({args[0]} < {args[1]})"
        elif op == "Where":
            expr = f"({args[1]} if {args[0]} else {args[2]})"
        else:
            raise RuntimeError(f"Unsupported sel2metal SSA op for Python: {op}")
        body.append(f"    {dst} = {expr}")
    body.append(f"    return float({out_reg})")
    return f"def sel_{fname}({sig}) -> float:\n" + "\n".join(body) + "\n"


def compile_with_native_sel_compilers(sel_path: Path) -> Tuple[str, str, str, str]:
    sel2metal_bin = _discover_sel2metal_bin()
    raw_sel = sel_path.read_text(encoding="utf-8")

    # 1. Canonical parse via native C++20 `sel2metal parse`
    canonical_sel = subprocess.check_output(
        [str(sel2metal_bin), "parse", str(sel_path)],
        text=True,
    )

    # Extract top-level numeric constants (`H`, `dt`, `g`, `drag`, `max_grad_*`) via official `sel.parse`
    stmts = sel.parse(raw_sel)
    consts: Dict[str, float] = {}
    for st in stmts:
        if isinstance(st, N.Def) and st.params is None and st.index is None and isinstance(st.body, N.Num):
            consts[st.name] = float(st.body.text)
    H_steps = int(consts["H"])
    dt_val = float(consts["dt"])
    g_val = float(consts["g"])
    drag_val = float(consts["drag"])

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 2. Emit native WebGPU WGSL compute kernels for `aim` via `sel2metal emit --target wgsl`
        aim_npz = td_path / "aim_probe.npz"
        np.savez(
            aim_npz,
            x0=-580.0, y0=24.8, z0=0.0,
            tx=580.0, ty=24.0, tz=0.0,
            w0=3.5, wz0=-2.5, swirl=2.2,
        )
        aim_wgsl = subprocess.check_output(
            [str(sel2metal_bin), "emit", str(sel_path), "aim", "--data", str(aim_npz), "--target", "wgsl"],
            text=True,
        )

        # 3. Compile standalone SEL -> Python/JAX program via official `sel.compiler.compile_file` (`python -m sel compile`)
        compiled_sel_py = sel_compiler.compile_file(
            [str(sel_path)],
            {
                "x0": -580.0, "y0": 24.8, "z0": 0.0,
                "tx": 580.0, "ty": 24.0, "tz": 0.0,
                "w0": 3.5, "wz0": -2.5, "swirl": 2.2,
            },
        )

        # 4. Lower all terrain/gradient/ocean/PDE/wind/shallow-water functions via `sel2metal ir` (using native C++20 `autodiff.cpp`)
        wrapper_lines = [raw_sel, ""]
        for fname, params in FN_SPECS:
            k = len(params)
            call_args = ", ".join(f"p[{i}]" for i in range(k))
            wrapper_lines.append(f"ir_{fname} = @[p: [{k}]] {fname}({call_args})")
        wrapper_sel = td_path / "hair_trigger_ir_targets.sel"
        wrapper_sel.write_text("\n".join(wrapper_lines) + "\n", encoding="utf-8")

        glsl_fns: List[str] = []
        water_glsl_fns: List[str] = []
        water_pde_glsl_fns: List[str] = []
        swe_glsl_fns: List[str] = []
        js_fns: List[str] = []
        py_fns: List[str] = []

        for fname, params in FN_SPECS:
            ir_txt = subprocess.check_output(
                [str(sel2metal_bin), "ir", str(wrapper_sel), f"ir_{fname}"],
                text=True,
            )
            insns, out_reg = _parse_sel2metal_forward_ssa(ir_txt, params)
            fn_g = _emit_ssa_fn_glsl(fname, params, insns, out_reg)
            fn_j = _emit_ssa_fn_js(fname, params, insns, out_reg)
            fn_p = _emit_ssa_fn_py(fname, params, insns, out_reg)
            if fname in SWE_FNS:
                swe_glsl_fns.append(fn_g)
            else:
                glsl_fns.append(fn_g)
            if fname in ("water", "water_grad_x", "water_grad_z"):
                water_glsl_fns.append(fn_g)
            if fname in ("pde_c2", "pde_wave_step"):
                water_pde_glsl_fns.append(fn_g)
            js_fns.append(fn_j)
            py_fns.append(fn_p)

    wgsl_mjs = (
        "// AUTO-GENERATED BY NATIVE C++20 `sel2metal emit --target wgsl` FROM `src/sel/hair_trigger_ballistics.sel`.\n"
        f"export const SEL2METAL_AIM_WGSL = {aim_wgsl!r};\n"
    )

    dt_g = _fmt_float_glsl(str(dt_val))
    g_g = _fmt_float_glsl(str(g_val))
    drag_g = _fmt_float_glsl(str(drag_val))

    glsl_common = "\n\n".join(glsl_fns) + f"""

vec3 sel_wind_field(vec3 p, float w0, float wz0, float swirl) {{
  return vec3(
    sel_wx(p.x, p.y, p.z, w0, wz0, swirl),
    sel_wy(p.x, p.y, p.z, w0, wz0, swirl),
    sel_wz(p.x, p.y, p.z, w0, wz0, swirl)
  );
}}

void sel_init_state(vec3 p0, vec3 u_vec, out vec3 p, out vec3 v) {{
  p = p0;
  v = vec3(
    u_vec.z * cos(u_vec.x) * cos(u_vec.y),
    u_vec.z * sin(u_vec.x),
    u_vec.z * cos(u_vec.x) * sin(u_vec.y)
  );
}}

void sel_step_state(inout vec3 p, inout vec3 v, float w0, float wz0, float swirl) {{
  vec3 w = sel_wind_field(p, w0, wz0, swirl);
  vec3 p_next = p + {dt_g} * v;
  vec3 v_next = vec3(
    v.x + {dt_g} * {drag_g} * (w.x - v.x),
    v.y + {dt_g} * ({drag_g} * (w.y - v.y) - {g_g}),
    v.z + {dt_g} * {drag_g} * (w.z - v.z)
  );
  p = p_next;
  v = v_next;
}}

float sel_aim_objective(vec3 hit, vec3 target, vec3 u_vec) {{
  vec3 d = hit - target;
  return dot(d, d) + 0.00045 * (u_vec.z * u_vec.z);
}}
"""

    water_glsl_block = "\n\n".join(water_glsl_fns)
    water_pde_glsl_block = "\n\n".join(water_pde_glsl_fns)
    swe_glsl_block = "\n\n".join(swe_glsl_fns)
    js_fns_block = "\n\n".join(js_fns)

    js_out = f"""// AUTO-GENERATED BY NATIVE `sel2metal` C++20 COMPILER (`sel2metal ir` + `autodiff.cpp` + `emit --target wgsl`)
// FROM `src/sel/hair_trigger_ballistics.sel` (zero ad-hoc Python AST differentiation).

export const HAIR_TRIGGER_SEL_SOURCE = {canonical_sel!r};
export const SEL_WATER_GLSL = `{water_glsl_block}`;
export const SEL_WATER_PDE_GLSL = `{water_pde_glsl_block}`;
export const SEL_SWE_GLSL = `{swe_glsl_block}`;
export const SEL_BALLISTICS_STEPS = {H_steps};
export const SEL_BALLISTICS_DT = {dt_val};
export const SEL_MAX_GRAD_TANK = {consts.get("max_grad_tank", 0.44)};
export const SEL_MAX_GRAD_HARVESTER = {consts.get("max_grad_harvester", 0.60)};
export const SEL_MAX_GRAD_TROOP = {consts.get("max_grad_troop", 1.15)};

{js_fns_block}

export const SEL_GLSL_COMMON = `#version 300 es
precision highp float;
{glsl_common}
`;

export const SEL_TRAJECTORY_TF_VERT = SEL_GLSL_COMMON + `
uniform vec3 u_origin;
uniform vec3 u_launch;
uniform vec3 u_windParams;
uniform sampler2D u_heightTex;
uniform float u_worldSpan;

out vec4 v_trajPoint;
out vec4 v_velWind;

float sampleHeightGPU(vec2 xz) {{
  vec2 uv = clamp((xz / u_worldSpan) + 0.5, 0.002, 0.998);
  return texture(u_heightTex, uv).r;
}}

void main() {{
  int targetStep = gl_VertexID;
  vec3 p;
  vec3 v;
  sel_init_state(u_origin, u_launch, p, v);
  float collided = 0.0;
  for (int t = 1; t <= {H_steps}; t++) {{
    if (t > targetStep) break;
    if (collided < 0.5) {{
      vec3 prevP = p;
      sel_step_state(p, v, u_windParams.x, u_windParams.y, u_windParams.z);
      float th = sampleHeightGPU(p.xz);
      if (t > 2 && p.y <= th) {{
        float prevTh = sampleHeightGPU(prevP.xz);
        float denom = max(1e-4, (prevP.y - prevTh) - (p.y - th));
        float frac = clamp((prevP.y - prevTh) / denom, 0.0, 1.0);
        p = mix(prevP, p, frac);
        p.y = sampleHeightGPU(p.xz);
        collided = 1.0;
      }}
    }}
  }}
  vec3 wVec = sel_wind_field(p, u_windParams.x, u_windParams.y, u_windParams.z);
  v_trajPoint = vec4(p, collided);
  v_velWind = vec4(v, length(wVec));
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}}
`;

export const SEL_PASSTHROUGH_FRAG = `#version 300 es
precision highp float;
out vec4 fragColor;
void main() {{ fragColor = vec4(0.0); }}
`;

export const SEL_ARGMIN_QUAD_VERT = `#version 300 es
precision highp float;
const vec2 QUAD[6] = vec2[6](
  vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
  vec2(-1.0,  1.0), vec2(1.0, -1.0), vec2( 1.0, 1.0)
);
out vec2 v_uv;
void main() {{
  vec2 q = QUAD[gl_VertexID];
  v_uv = q * 0.5 + 0.5;
  gl_Position = vec4(q, 0.0, 1.0);
}}
`;

export const SEL_ARGMIN_SOLVER_FRAG = SEL_GLSL_COMMON + `
in vec2 v_uv;
uniform vec3 u_origin;
uniform vec3 u_target;
uniform vec3 u_windParams;
uniform float u_baseAzim;
uniform sampler2D u_heightTex;
uniform float u_worldSpan;
out vec4 outBest;

float sampleHeightGPU(vec2 xz) {{
  vec2 uv = clamp((xz / u_worldSpan) + 0.5, 0.002, 0.998);
  return texture(u_heightTex, uv).r;
}}

void main() {{
  float el = radians(mix(20.0, 48.0, v_uv.y));
  float az = u_baseAzim + radians(mix(-18.0, 18.0, v_uv.x));
  float bestCost = 1.0e12;
  float bestPw = 118.0;

  for (int pi = 0; pi < 20; pi++) {{
    float pw = 76.0 + float(pi) * 4.8;
    vec3 u_vec = vec3(el, az, pw);
    vec3 p;
    vec3 v;
    sel_init_state(u_origin, u_vec, p, v);
    float ridgePenalty = 0.0;
    for (int t = 1; t <= {H_steps}; t++) {{
      vec3 prevP = p;
      sel_step_state(p, v, u_windParams.x, u_windParams.y, u_windParams.z);
      float th = sampleHeightGPU(p.xz);
      if (t > 2 && p.y <= th) {{
        float prevTh = sampleHeightGPU(prevP.xz);
        float denom = max(1e-4, (prevP.y - prevTh) - (p.y - th));
        float frac = clamp((prevP.y - prevTh) / denom, 0.0, 1.0);
        p = mix(prevP, p, frac);
        p.y = th;
        float dTarget = length(p.xz - u_target.xz);
        if (dTarget > 12.0) ridgePenalty = 160.0;
        break;
      }}
    }}
    float cost = sel_aim_objective(p, u_target, u_vec) + ridgePenalty;
    if (cost < bestCost) {{
      bestCost = cost;
      bestPw = pw;
    }}
  }}
  outBest = vec4(el, az, bestPw, bestCost);
}}
`;

export class SelWebGLBallisticsEngine {{
  constructor(worldSpan = 1800.0, gridN = 288) {{
    this.worldSpan = worldSpan;
    this.gridN = gridN;
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const gl = canvas.getContext("webgl2", {{ antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false }});
    if (!gl) throw new Error("WebGL2 required for compiled SEL ballistics engine");
    this.gl = gl;
    this.extFloat = gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear");
    this._initPrograms();
  }}

  _compileShader(type, src) {{
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("SEL->WebGL2 shader compile error: " + log);
    }}
    return sh;
  }}

  _initPrograms() {{
    const gl = this.gl;
    const tfVert = this._compileShader(gl.VERTEX_SHADER, SEL_TRAJECTORY_TF_VERT);
    const tfFrag = this._compileShader(gl.FRAGMENT_SHADER, SEL_PASSTHROUGH_FRAG);
    const tfProg = gl.createProgram();
    gl.attachShader(tfProg, tfVert);
    gl.attachShader(tfProg, tfFrag);
    gl.transformFeedbackVaryings(tfProg, ["v_trajPoint", "v_velWind"], gl.SEPARATE_ATTRIBS);
    gl.linkProgram(tfProg);
    if (!gl.getProgramParameter(tfProg, gl.LINK_STATUS)) {{
      throw new Error("SEL->WebGL2 TF link error: " + gl.getProgramInfoLog(tfProg));
    }}
    this.tfProg = tfProg;
    this.tfVao = gl.createVertexArray();
    this.tfCount = SEL_BALLISTICS_STEPS + 1;
    this.tfBufPos = gl.createBuffer();
    this.tfBufVel = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufPos);
    gl.bufferData(gl.ARRAY_BUFFER, this.tfCount * 4 * 4, gl.DYNAMIC_READ);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufVel);
    gl.bufferData(gl.ARRAY_BUFFER, this.tfCount * 4 * 4, gl.DYNAMIC_READ);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.tfObj = gl.createTransformFeedback();

    this.heightTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const zeroH = new Float32Array(this.gridN * this.gridN);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, this.gridN, this.gridN, 0, gl.RED, gl.FLOAT, zeroH);

    this.solverSize = 48;
    if (this.extFloat) {{
      const qVert = this._compileShader(gl.VERTEX_SHADER, SEL_ARGMIN_QUAD_VERT);
      const sFrag = this._compileShader(gl.FRAGMENT_SHADER, SEL_ARGMIN_SOLVER_FRAG);
      const sProg = gl.createProgram();
      gl.attachShader(sProg, qVert);
      gl.attachShader(sProg, sFrag);
      gl.linkProgram(sProg);
      if (!gl.getProgramParameter(sProg, gl.LINK_STATUS)) {{
        throw new Error("SEL->WebGL2 Argmin link error: " + gl.getProgramInfoLog(sProg));
      }}
      this.solverProg = sProg;
      this.solverVao = gl.createVertexArray();
      this.solverTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.solverTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, this.solverSize, this.solverSize, 0, gl.RGBA, gl.FLOAT, null);
      this.solverFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.solverFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.solverTex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.solverReadBuf = new Float32Array(this.solverSize * this.solverSize * 4);
    }}
  }}

  uploadHeightField(heightsFloat32, gridN, worldSpan) {{
    const gl = this.gl;
    this.gridN = gridN;
    this.worldSpan = worldSpan;
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, gridN, gridN, 0, gl.RED, gl.FLOAT, heightsFloat32);
  }}

  integrateTrajectoryGPU(originXYZ, elevDeg, azimDeg, power, windParams) {{
    const gl = this.gl;
    gl.useProgram(this.tfProg);
    gl.bindVertexArray(this.tfVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.tfProg, "u_heightTex"), 0);
    gl.uniform1f(gl.getUniformLocation(this.tfProg, "u_worldSpan"), this.worldSpan);
    gl.uniform3f(gl.getUniformLocation(this.tfProg, "u_origin"), originXYZ[0], originXYZ[1], originXYZ[2]);
    gl.uniform3f(
      gl.getUniformLocation(this.tfProg, "u_launch"),
      (elevDeg * Math.PI) / 180.0,
      (azimDeg * Math.PI) / 180.0,
      power
    );
    gl.uniform3f(gl.getUniformLocation(this.tfProg, "u_windParams"), windParams[0], windParams[1], windParams[2]);

    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.tfObj);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, this.tfBufPos);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 1, this.tfBufVel);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, this.tfCount);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);

    const outPos = new Float32Array(this.tfCount * 4);
    const outVel = new Float32Array(this.tfCount * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufPos);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, outPos);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufVel);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, outVel);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    const points = [];
    let impactXYZ = [outPos[0], outPos[1], outPos[2]];
    let maxWindSpeed = 0;
    for (let i = 0; i < this.tfCount; i++) {{
      const px = outPos[i * 4], py = outPos[i * 4 + 1], pz = outPos[i * 4 + 2], hit = outPos[i * 4 + 3];
      maxWindSpeed = Math.max(maxWindSpeed, outVel[i * 4 + 3]);
      points.push([px, py, pz]);
      impactXYZ = [px, py, pz];
      if (hit > 0.5) break;
    }}
    return {{ points, impactXYZ, maxWindSpeed, gpuSteps: points.length }};
  }}

  solveOptimalAimGPU(originXYZ, targetXYZ, windParams) {{
    const baseAz = Math.atan2(targetXYZ[2] - originXYZ[2], targetXYZ[0] - originXYZ[0]);
    if (!this.solverProg || !this.extFloat) {{
      return {{ elevDeg: 36, azimDeg: Math.round((baseAz * 180) / Math.PI), power: 126, cost: 0 }};
    }}
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solverFbo);
    gl.viewport(0, 0, this.solverSize, this.solverSize);
    gl.useProgram(this.solverProg);
    gl.bindVertexArray(this.solverVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.solverProg, "u_heightTex"), 0);
    gl.uniform1f(gl.getUniformLocation(this.solverProg, "u_worldSpan"), this.worldSpan);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_origin"), originXYZ[0], originXYZ[1], originXYZ[2]);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_target"), targetXYZ[0], targetXYZ[1], targetXYZ[2]);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_windParams"), windParams[0], windParams[1], windParams[2]);
    gl.uniform1f(gl.getUniformLocation(this.solverProg, "u_baseAzim"), baseAz);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, this.solverSize, this.solverSize, gl.RGBA, gl.FLOAT, this.solverReadBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    let bestIdx = 0;
    let bestCost = Infinity;
    const buf = this.solverReadBuf;
    for (let i = 0; i < buf.length; i += 4) {{
      if (buf[i + 3] < bestCost) {{
        bestCost = buf[i + 3];
        bestIdx = i;
      }}
    }}
    return {{
      elevDeg: Math.round((buf[bestIdx] * 180.0) / Math.PI),
      azimDeg: Math.round((buf[bestIdx + 1] * 180.0) / Math.PI),
      power: Math.round(buf[bestIdx + 2]),
      cost: Number(bestCost.toFixed(3)),
    }};
  }}
}}
"""

    py_fns_block = "\n\n".join(py_fns)
    py_out = f'''"""AUTO-GENERATED BY NATIVE `sel2metal` C++20 COMPILER (`sel2metal ir` + `autodiff.cpp`)
FROM `src/sel/hair_trigger_ballistics.sel` (paired with `hair_trigger_sel_program.py` from `python -m sel compile`).
"""
from __future__ import annotations
import math
from typing import Callable, List, Tuple

HAIR_TRIGGER_SEL_SOURCE = {canonical_sel!r}
SEL_H = {H_steps}
SEL_DT = {dt_val}
SEL_G = {g_val}
SEL_DRAG = {drag_val}

{py_fns_block}


def sel_wind_vec3(x: float, y: float, z: float, w0: float, wz0: float, swirl: float) -> Tuple[float, float, float]:
    return (
        sel_wx(x, y, z, w0, wz0, swirl),
        sel_wy(x, y, z, w0, wz0, swirl),
        sel_wz(x, y, z, w0, wz0, swirl),
    )


def sel_integrate_3d(
    x0: float,
    y0: float,
    z0: float,
    elev_deg: float,
    azim_deg: float,
    power: float,
    w0: float,
    wz0: float,
    swirl: float,
    height_fn: Callable[[float, float], float],
) -> Tuple[List[List[float]], Tuple[float, float, float]]:
    el_rad = math.radians(elev_deg)
    az_rad = math.radians(azim_deg)
    px, py, pz = float(x0), float(y0), float(z0)
    vx = power * math.cos(el_rad) * math.cos(az_rad)
    vy = power * math.sin(el_rad)
    vz = power * math.cos(el_rad) * math.sin(az_rad)
    arc: List[List[float]] = [[round(px, 2), round(py, 2), round(pz, 2)]]
    hit = (px, py, pz)
    for t in range(1, SEL_H + 1):
        prev_x, prev_y, prev_z = px, py, pz
        wx_v = sel_wx(px, py, pz, w0, wz0, swirl)
        wy_v = sel_wy(px, py, pz, w0, wz0, swirl)
        wz_v = sel_wz(px, py, pz, w0, wz0, swirl)
        nx = px + SEL_DT * vx
        ny = py + SEL_DT * vy
        nz = pz + SEL_DT * vz
        nvx = vx + SEL_DT * SEL_DRAG * (wx_v - vx)
        nvy = vy + SEL_DT * (SEL_DRAG * (wy_v - vy) - SEL_G)
        nvz = vz + SEL_DT * SEL_DRAG * (wz_v - vz)
        px, py, pz, vx, vy, vz = nx, ny, nz, nvx, nvy, nvz
        th = height_fn(px, pz)
        if t > 2 and py <= th:
            prev_th = height_fn(prev_x, prev_z)
            denom = max(1e-4, (prev_y - prev_th) - (py - th))
            frac = max(0.0, min(1.0, (prev_y - prev_th) / denom))
            hx = prev_x + (px - prev_x) * frac
            hz = prev_z + (pz - prev_z) * frac
            hy = height_fn(hx, hz)
            arc.append([round(hx, 2), round(hy, 2), round(hz, 2)])
            hit = (hx, hy, hz)
            break
        if t % 3 == 0:
            arc.append([round(px, 2), round(py, 2), round(pz, 2)])
        hit = (px, py, pz)
        if abs(px) > 1700.0 or abs(pz) > 1700.0:
            break
    return arc, hit


def _r2(v: float) -> float:
    """JS Number(v.toFixed(2)): half away from zero, as in hair_trigger_aim.sel."""
    return math.copysign(math.floor(abs(v) * 100.0 + 0.5) / 100.0, v if v != 0.0 else 1.0)


def _hypot2(a: float, c: float) -> float:
    """V8 Math.hypot(a, c): scale by the larger absolute value."""
    m = max(abs(a), abs(c))
    if m == 0.0:
        return 0.0
    return math.sqrt((abs(a) / m) ** 2 + (abs(c) / m) ** 2) * m


def _aim_hit(
    x0: float,
    y0: float,
    z0: float,
    elev_deg: float,
    azim_deg: float,
    power: float,
    w0: float,
    wz0: float,
    swirl: float,
    height_fn: Callable[[float, float], float],
) -> Tuple[float, float, float]:
    """Hit point of integratePureSel3dArc: stop at the first step t > 6 below ground."""
    el_rad = math.radians(elev_deg)
    az_rad = math.radians(azim_deg)
    px, py, pz = float(x0), float(y0), float(z0)
    vx = power * math.cos(el_rad) * math.cos(az_rad)
    vy = power * math.sin(el_rad)
    vz = power * math.cos(el_rad) * math.sin(az_rad)
    last = (_r2(px), _r2(py), _r2(pz))
    for t in range(1, SEL_H + 1):
        wx_v = sel_wx(px, py, pz, w0, wz0, swirl)
        wy_v = sel_wy(px, py, pz, w0, wz0, swirl)
        wz_v = sel_wz(px, py, pz, w0, wz0, swirl)
        px = px + vx * SEL_DT
        py = py + vy * SEL_DT
        pz = pz + vz * SEL_DT
        vx = vx + SEL_DRAG * (wx_v - vx) * SEL_DT
        vy = vy + (-SEL_G + SEL_DRAG * (wy_v - vy)) * SEL_DT
        vz = vz + SEL_DRAG * (wz_v - vz) * SEL_DT
        gh = height_fn(px, pz)
        if t % 4 == 0 or py <= gh:
            last = (_r2(px), _r2(max(gh, py)), _r2(pz))
        if t > 6 and py <= gh:
            return (_r2(px), _r2(gh), _r2(pz))
    return last


def sel_solve_argmin_aim(
    x0: float,
    y0: float,
    z0: float,
    tx: float,
    ty: float,
    tz: float,
    w0: float,
    wz0: float,
    swirl: float,
    height_fn: Callable[[float, float], float],
) -> Tuple[float, float, float]:
    """Same search as solvePureSelArgminAim / hair_trigger_aim.sel aimsolve.

    Start (34, baseAz, vGuess), then a 5 x 5 x 4 grid (first strict improvement wins),
    then up to 16 x 6 pattern-search trials. Loss uses y-weight 0.35 and no ridge penalty.
    """
    base_az = (math.atan2(tz - z0, tx - x0) * 180.0) / math.pi
    dist2d = _hypot2(tx - x0, tz - z0)
    v_guess = max(45.0, min(210.0, math.sqrt(max(200.0, dist2d * 9.81 * 1.38))))

    def loss_of(el: float, az: float, spd: float) -> float:
        hx, hy, hz = _aim_hit(x0, y0, z0, el, az, spd, w0, wz0, swirl, height_fn)
        dx, dy, dz = hx - tx, hy - ty, hz - tz
        return dx * dx + 0.35 * dy * dy + dz * dz + 0.00045 * spd * spd

    best_el, best_az, best_spd = 34.0, base_az, v_guess
    best_loss = loss_of(best_el, best_az, best_spd)
    for d_el in (-12.0, -5.0, 0.0, 6.0, 13.0):
        for d_az in (-10.0, -4.0, 0.0, 4.0, 10.0):
            for s_mul in (0.82, 0.96, 1.10, 1.26):
                el = max(12.0, min(68.0, 34.0 + d_el))
                az = base_az + d_az
                spd = max(35.0, min(230.0, v_guess * s_mul))
                loss = loss_of(el, az, spd)
                if loss < best_loss:
                    best_loss, best_el, best_az, best_spd = loss, el, az, spd

    step_el, step_az, step_spd = 4.0, 3.2, 8.0
    for _ in range(16):
        improved = False
        for sgn in (-1.0, 1.0):
            c_el = max(10.0, min(72.0, best_el + sgn * step_el))
            l_el = loss_of(c_el, best_az, best_spd)
            if l_el < best_loss:
                best_loss, best_el, improved = l_el, c_el, True
            c_az = best_az + sgn * step_az
            l_az = loss_of(best_el, c_az, best_spd)
            if l_az < best_loss:
                best_loss, best_az, improved = l_az, c_az, True
            c_spd = max(30.0, min(240.0, best_spd + sgn * step_spd))
            l_spd = loss_of(best_el, best_az, c_spd)
            if l_spd < best_loss:
                best_loss, best_spd, improved = l_spd, c_spd, True
        if not improved:
            step_el *= 0.52
            step_az *= 0.52
            step_spd *= 0.52
            if step_spd < 0.08:
                break
    return (_r2(best_el), _r2(best_az), _r2(best_spd))
'''
    return js_out, py_out, wgsl_mjs, compiled_sel_py


def main() -> int:
    sel_path = REPO_ROOT / "src" / "sel" / "hair_trigger_ballistics.sel"
    out_js = REPO_ROOT / "files" / "avatar" / "sel_ballistics_webgl.js"
    out_py = REPO_ROOT / "src" / "python" / "textarena" / "sel_ballistics_compiled.py"
    out_wgsl = REPO_ROOT / "src" / "web" / "shaders" / "sel2metal-ballistics-wgsl.mjs"
    out_sel_prog = REPO_ROOT / "src" / "python" / "textarena" / "hair_trigger_sel_program.py"

    js_code, py_code, wgsl_code, sel_prog_code = compile_with_native_sel_compilers(sel_path)
    out_js.write_text(js_code, encoding="utf-8")
    out_py.write_text(py_code, encoding="utf-8")
    out_wgsl.write_text(wgsl_code, encoding="utf-8")
    out_sel_prog.write_text(sel_prog_code, encoding="utf-8")
    print(
        f"[sel2metal+sel] Compiled {sel_path.name} via native sel2metal & sel.compiler -> "
        f"{out_js.name} ({len(js_code)} B), {out_py.name} ({len(py_code)} B), "
        f"{out_wgsl.name} ({len(wgsl_code)} B), {out_sel_prog.name} ({len(sel_prog_code)} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
