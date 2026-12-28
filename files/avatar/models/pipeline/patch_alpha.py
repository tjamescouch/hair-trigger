"""Post-export patch: set correct alphaMode per material in the .vrm glb.

Run with `python3 patch_alpha.py [--variant NAME]` (default kaldera)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variants import current, work_dir

V = current()
WORK = work_dir(V)

import json, struct

PATH = WORK + f"/{V['name']}.vrm"
# Verified against three.js r160 (kaldera's avatar/index.html):
# - solids OPAQUE, else transparency sorting lets blended hair occlude the face
# - hair MASK (depth-writes → crown self-occludes; BLEND leaves a dark backface blob)
# - eyes need BLEND for the transparent cornea shell over the iris
# The per-variant lists live in variants.py ("opaque", "blend", "mask").
OPAQUE = set(V["opaque"])
BLEND = set(V["blend"])
MASK = dict(V["mask"])

with open(PATH, "rb") as f:
    magic, ver, total = struct.unpack("<III", f.read(12))
    clen, ctype = struct.unpack("<II", f.read(8))
    jbytes = f.read(clen)
    rest = f.read()

j = json.loads(jbytes)
for m in j["materials"]:
    n = m["name"]
    if n in OPAQUE:
        m["alphaMode"] = "OPAQUE"
        m.pop("alphaCutoff", None)
        m["doubleSided"] = False
    elif n in BLEND:
        m["alphaMode"] = "BLEND"
        m["doubleSided"] = True
    elif n in MASK:
        m["alphaMode"] = "MASK"
        m["alphaCutoff"] = MASK[n]
        m["doubleSided"] = True
    print(n, "->", m["alphaMode"], "doubleSided:", m.get("doubleSided"))

out = json.dumps(j, separators=(",", ":")).encode()
pad = (4 - len(out) % 4) % 4
out += b" " * pad
blob = struct.pack("<III", magic, ver, 12 + 8 + len(out) + len(rest)) + \
       struct.pack("<II", len(out), ctype) + out + rest
with open(PATH, "wb") as f:
    f.write(blob)
print("PATCHED", len(blob))
