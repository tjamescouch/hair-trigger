# Avatar generation pipeline (kaldera.vrm, commander.vrm)

Fully scripted, reproducible pipeline that generates original parametric characters
(no found assets, no likeness) built from CC0 inputs and released under MIT. Runs
headless in Blender. One pipeline serves every character; `variants.py` holds each
character's parameters:
- `kaldera` (default): `../kaldera.vrm`, the talking avatar/theatre character;
- `commander`: `../commander.vrm`, the human commander in Hair Trigger. She is a general
  in an olive service uniform, and her gear is modelled from scratch by the script.

## Prerequisites

- Blender 4.2+ (built with 5.0.1) with two extensions from extensions.blender.org:
  `blender --command extension install mpfb` and `... install vrm`
  (MPFB is the MakeHuman character generator, GPL *tool* — its **output is CC0**.
  The VRM addon is MIT.)
- CC0 asset packs extracted into MPFB's user data dir
  (`~/Library/Application Support/Blender/<ver>/extensions/.user/blender_org/mpfb/data`):
  - `makehuman_system_assets_cc0.zip` (eyes/teeth/tongue/skins)
  - `faceunits01.zip` (ARKit face-unit morph targets)
  - `eyebrows01_cc0.zip`, `eyelashes01_cc0.zip`, `hair01_cc0.zip`, `skins01_cc0.zip`
  from https://files.makehumancommunity.org/ (see assetpacks index at
  static.makehumancommunity.org/assets/assetpacks.html — use the `_cc0` variants).

## Run

```sh
export KALDERA_AVATAR_WORK=/tmp/kaldera-avatar-work   # intermediate .blend/.png/.vrm
B=/Applications/Blender.app/Contents/MacOS/Blender
$B -b -P gen_character.py       # stage A: parametric character + assets + rig
$B -b -P bake_expressions.py    # stage B: bake 7 VRM expression morphs (+ followers)
$B -b -P export_vrm.py          # stage C: humanoid map, expressions, meta, export
python3 patch_alpha.py          # stage D: fix alphaMode per material in the glb
cp $KALDERA_AVATAR_WORK/kaldera.vrm ../kaldera.vrm
```

Each stage renders preview PNGs into the work dir — look at them before shipping.

The commander variant uses its own stage B (`build_uniform.py`) instead of the expression bake:

```sh
export AVATAR_WORK=/tmp/commander-avatar-work
$B -b -P gen_character.py -- --variant commander
$B -b -P build_uniform.py -- --variant commander   # uniform, gear, game budget, previews
$B -b -P export_vrm.py    -- --variant commander
python3 patch_alpha.py --variant commander
cp $AVATAR_WORK/commander.vrm ../commander.vrm
```

`build_uniform.py`:
- bakes the body shape and drops every shape key;
- deletes the masked vertices (`common.py`, shared with stage B);
- recolours the suit into the uniform with a numpy gradient map, and darkens the hair;
- rescales the textures to `max_texture`;
- decimates the meshes;
- models the cap, shoulder boards, ribbons, belt, buckle and holster from measurements of the fitted
  body. It casts rays against the head, hair and suit, so the gear sits on the surface.

Each piece is skinned: rigid to `head`, `spine01` or `root`, blended `clavicle` to `shoulder01`
for the boards, and weights copied from the suit for the belt. It renders the rest pose and an
arms-down pose (which checks that the gear follows the bones) from the front, side,
three-quarter, back and close-up, plus a game-distance shot.

## Why each stage exists

- **A** (`gen_character.py`): MPFB `HumanService.deserialize_from_dict` builds the
  character from the parameter dict at the top of the file — body macros, face-shape
  targets, skin/eyes/hair/suit assets. Change appearance here.
- **B** (`bake_expressions.py`): loads ARKit face units as shape keys, composes the
  7 kaldera presets (`PRESETS` dict) arithmetically on the basemesh, then *refits*
  eyebrows/eyelashes/teeth/tongue per preset so they get matching morphs (lashes
  follow blinks, teeth follow the jaw). Also deletes helper/masked vertices for real
  (VRM has no mask modifiers) and swaps eyes to the green material.
- **C** (`export_vrm.py`): maps the MakeHuman skeleton to VRM1 humanoid bones
  (`BONE_MAP`), binds each `vrm_*` shape key to its VRM expression preset, sets
  bone-driven lookAt ranges and permissive meta, exports VRM 1.0 with dense (non-
  sparse) morph accessors.
- **D** (`patch_alpha.py`): Blender's glTF exporter marks every MPFB material BLEND;
  three.js transparency sorting then lets the blended hair occlude the face. The
  patch sets skin/teeth/tongue/suit to OPAQUE, hair to MASK (depth-writes, so its
  crown self-occludes correctly), and keeps eyes/brows/lashes BLEND — the eye
  material needs alpha for its transparent cornea shell.

## License

The commander's asset list and licences are in `../README.md`. Every input is CC0 (MakeHuman community assets; MakeHuman-generated characters are
themselves CC0 by project policy). The generated `kaldera.vrm` is released under the
MIT license; the embedded VRM meta carries the most permissive usage flags and points
`otherLicenseUrl` at MIT. Attribution appreciated, not required.
