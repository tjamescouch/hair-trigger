"""Character variants for the scripted avatar pipeline.

Every stage imports `current()` and reads the parameters of the selected variant, so one
pipeline builds every character. Pick the variant with `-- --variant NAME` after the
Blender script (or AVATAR_VARIANT=NAME in the environment); the default is `kaldera`.

- `kaldera`: the talking avatar / theatre character (`../kaldera.vrm`). Full face
  expressions, high-poly, 2k textures. Unchanged from the original pipeline.
- `commander`: the human-played commander in Hair Trigger (`../commander.vrm`). A general
  in an olive service uniform with a modelled peaked cap, shoulder boards with stars, ribbon
  bars, belt and holster (stage B `build_uniform.py`). Game budget: low poly, 1k (or smaller)
  textures, no face expressions (the game never drives the commander's face).
"""
import os
import sys

# Every asset below is CC0 (makehuman_system assets; MakeHuman-generated characters are
# CC0 by project policy). Checked against the asset-pack index (packs/*.json "license")
# and each file's header ("released as CC0"). Community assets whose file header and pack
# index disagree (e.g. a hair bun marked AGPL3 in its .mhclo) are deliberately not used.

KALDERA = {
    "name": "kaldera",
    "vrm_name": "Kaldera",
    "human_info": {
        "phenotype": {
            "gender": 0.0,          # fully female
            "age": 0.42,            # young adult
            "muscle": 0.45,
            "weight": 0.47,
            "proportions": 0.65,    # toward idealized
            "height": 0.55,
            "cupsize": 0.5,
            "firmness": 0.5,
            "race": {"asian": 0.20, "caucasian": 0.65, "african": 0.15},
        },
        "rig": "default",
        "eyes": "high-poly/high-poly.mhclo",
        "eyebrows": "eyebrow010/eyebrow010.mhclo",
        "eyelashes": "eyelashes02/eyelashes02.mhclo",
        "teeth": "teeth_base/teeth_base.mhclo",
        "tongue": "tongue01/tongue01.mhclo",
        "hair": "toigo_blunt_bob_with_bangs/toigo_blunt_bob_with_bangs.mhclo",
        "proxy": "",
        # subtle original-face targets for a distinct character
        "targets": [
            {"target": "cheek/l-cheek-bones-incr", "value": 0.35},
            {"target": "cheek/r-cheek-bones-incr", "value": 0.35},
            {"target": "chin/chin-bones-decr", "value": 0.2},
            {"target": "eyes/l-eye-corner1-up", "value": 0.15},
            {"target": "eyes/r-eye-corner1-up", "value": 0.15},
            {"target": "mouth/mouth-scale-horiz-incr", "value": 0.15},
            {"target": "nose/nose-scale-vert-decr", "value": 0.2},
        ],
        "clothes": ["female_elegantsuit01/female_elegantsuit01.mhclo"],
        "skin_mhmat": "toigo_light_skin_with_natural_makeup/toigo_light_skin_with_natural_makeup.mhmat",
        "skin_material_type": "ENHANCED_SSS",
        "eyes_material_type": "MAKESKIN",
        "skin_material_settings": {},
        "eyes_material_settings": {},
        "expressions": [],
        "alternative_materials": {},
    },
    "subdiv_levels": 2,
    # objects whose name contains a key get a SUBSURF of that level applied in stage A
    "subdivide": {"elegantsuit": 2, "hair": 1, "bob": 1},
    "stage_b": "bake_expressions.py",
    "expressions": True,
    # glTF alphaMode per material (stage D). Stage C also marks `export_opaque_extra` OPAQUE in
    # Blender before export; stage D then gives the eyes BLEND for the transparent cornea.
    "opaque": ["Human.body", "Human.teeth_base", "Human.tongue01", "Human.female_elegantsuit01"],
    "export_opaque_extra": ["green_eyes"],
    "blend": ["green_eyes", "Human.eyebrow010", "Human.eyelashes02"],
    "mask": {"Human.toigo_blunt_bob_with_bangs": 0.4},
}

COMMANDER = {
    "name": "commander",
    "vrm_name": "Hair Trigger General",
    "human_info": {
        "phenotype": {
            "gender": 0.0,          # female
            "age": 0.68,            # around fifty: a senior officer
            "muscle": 0.55,
            "weight": 0.5,
            "proportions": 0.5,     # average, not idealised
            "height": 0.6,
            "cupsize": 0.4,
            "firmness": 0.5,
            "race": {"asian": 0.25, "caucasian": 0.35, "african": 0.40},
        },
        "rig": "default",
        "eyes": "low-poly/low-poly.mhclo",
        "eyebrows": "eyebrow006/eyebrow006.mhclo",
        "eyelashes": "",
        "teeth": "",
        "tongue": "",
        "hair": "ponytail01/ponytail01.mhclo",  # tied back; sits under a cap
        "proxy": "",
        # original face: a firm jaw and brow, nothing from a real person
        "targets": [
            {"target": "chin/chin-width-incr", "value": 0.25},
            {"target": "cheek/l-cheek-bones-incr", "value": 0.2},
            {"target": "cheek/r-cheek-bones-incr", "value": 0.2},
            {"target": "nose/nose-scale-horiz-incr", "value": 0.15},
            {"target": "mouth/mouth-scale-horiz-decr", "value": 0.1},
        ],
        # The man's suit gives a structured tunic (jacket, shirt, tie, trousers, shoes);
        # stage B recolours it into an olive service uniform. shoes03 are black boots.
        "clothes": ["male_elegantsuit01/male_elegantsuit01.mhclo", "shoes03/shoes03.mhclo"],
        "skin_mhmat": "middleage_african_female/middleage_african_female.mhmat",
        "skin_material_type": "MAKESKIN",
        "eyes_material_type": "MAKESKIN",
        "skin_material_settings": {},
        "eyes_material_settings": {},
        "expressions": [],
        "alternative_materials": {},
    },
    "subdiv_levels": 0,
    "subdivide": {},
    "stage_b": "build_uniform.py",
    "expressions": False,
    # texture edge length in the exported file (stage B rescales and re-encodes)
    "max_texture": 1024,
    # decimate ratio per object-name key (stage B), applied after masked-vertex deletion
    "decimate": {"elegantsuit": 0.5, "shoes03": 0.35, "ponytail01": 0.6, "Human": 0.75},
    "opaque": ["cmdr_skin", "cmdr_eyes", "cmdr_uniform", "cmdr_boots", "cmdr_gear_olive",
               "cmdr_gear_leather", "cmdr_gear_gold", "cmdr_gear_visor", "cmdr_gear_trim",
               "cmdr_gear_ribbons"],
    "blend": [],
    "mask": {"cmdr_hair": 0.45, "cmdr_brows": 0.4},
}

VARIANTS = {"kaldera": KALDERA, "commander": COMMANDER}


def current():
    """The variant named by `--variant NAME` (after Blender's `--`) or AVATAR_VARIANT."""
    name = os.environ.get("AVATAR_VARIANT", "kaldera")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if "--variant" in argv:
        name = argv[argv.index("--variant") + 1]
    if name not in VARIANTS:
        raise SystemExit(f"unknown variant {name!r}; choose one of {sorted(VARIANTS)}")
    return VARIANTS[name]


def work_dir(v):
    """Intermediate .blend/.png/.vrm folder. Kaldera keeps her original default."""
    default = "/tmp/kaldera-avatar-work" if v["name"] == "kaldera" else f"/tmp/{v['name']}-avatar-work"
    env = "KALDERA_AVATAR_WORK" if v["name"] == "kaldera" else "AVATAR_WORK"
    d = os.environ.get(env, default)
    os.makedirs(d, exist_ok=True)
    return d
