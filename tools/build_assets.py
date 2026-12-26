#!/usr/bin/env python3
"""Downloads and compiles real artist-sculpted Star Wars .obj models and textures
into assets/ships.eawm (binary Metal vertex pack) and assets/textures/*.jpg for eaw-blood.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT, "assets")
TEX_DIR = os.path.join(ASSETS_DIR, "textures")
TMP_DIR = "/tmp/eaw_blood_raw"

OG = "https://raw.githubusercontent.com/MichaelEGA/Open-Galaxy/main/"
XW = "https://raw.githubusercontent.com/JohnnyCheese/TTS_X-Wing2.0/master/"
OS = "https://raw.githubusercontent.com/Ocdeed/Opensky/main/public/textures/"

# (mesh_id, name, obj_url, diff_url, em_url, target_max_extent, rot_xyz_deg, tex_size)
# rot_xyz_deg aligns model nose -> +Z and dorsal -> +Y (verified via bounding box & visual render).
SHIPS = [
    (0, "star_destroyer",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/IMP_IMPERATOR_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     46.0, (0, 0, 0), 1024),
    (1, "victory_cruiser",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Victory_II_Destroyer/IMP_VICTORY_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     30.0, (0, 0, 0), 512),
    (2, "tartan_lancer",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Lancer_Frigate/LANCER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Lancer_Frigate/Imp_Lancer_Frigate_LOD0.psd",
     None,
     17.0, (0, 0, 0), 512),
    (3, "tie_fighter",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Fighter/tie.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Fighter/IMP_TIE_FIGHTER_EXPORT copy-RGB.jpg",
     None,
     5.4, (0, 0, 0), 512),
    (4, "tie_bomber",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Bomber/TIE_BOMBER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Bomber/TIEBOMBER.psd",
     None,
     6.2, (0, 0, 0), 512),
    (5, "imperial_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_GOLAN_II/IMP_GOLAN_II_PLATFORM.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     54.0, (0, 0, 0), 512),
    (6, "mon_calamari",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/REB_MC_80_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80.psd",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80_light.jpg",
     44.0, (0, 0, 0), 1024),
    (7, "nebulon_frigate",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/IMP_NEBULON_B_FRIGATE.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/Imp_Nebulon_B_Frigate_export_temp copy.psd",
     None,
     28.0, (0, 0, 0), 1024),
    (8, "corellian_corvette",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/cr90.obj",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/Textures/red.jpg",
     None,
     16.5, (0, 180, 0), 512),
    (9, "xwing",
     XW + "assets/ships-v2/small/t65xwing/xwing_open.obj",
     XW + "assets/ships-v2/small/t65xwing/Textures/1/luke.jpg",
     None,
     6.0, (0, 180, 0), 512),
    (10, "ywing",
     XW + "assets/ships-v2/small/btlbywing/BTLB_YWINGv2.obj",
     XW + "assets/ships-v2/small/btlbywing/Textures/1/standard.jpg",
     None,
     6.6, (0, 180, 0), 512),
    (11, "rebel_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/IMP_CRUISER_SHIPYARD.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/cruiseryard_export.psd",
     None,
     52.0, (0, 0, 0), 1024),
]

PLANET_TEXTURES = [
    ("planet_day.jpg", OS + "2k_earth_daymap.jpg", 1024),
    ("planet_clouds.jpg", OS + "2k_earth_clouds.jpg", 1024),
    ("planet_night.jpg", OS + "2k_earth_nightmap.jpg", 1024),
]


def quote_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, urllib.parse.quote(parts.path), parts.query, parts.fragment))


def download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 128:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(quote_url(url), headers={"User-Agent": "eaw-blood-asset-builder"})
    with urllib.request.urlopen(req, timeout=45) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)


def convert_tex(src: str, dst_jpg: str, max_dim: int):
    os.makedirs(os.path.dirname(dst_jpg), exist_ok=True)
    subprocess.run(
        ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "84", "-Z", str(max_dim), src, "--out", dst_jpg],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def rot_vec(v, rx_deg, ry_deg, rz_deg):
    x, y, z = v
    if rx_deg:
        a = math.radians(rx_deg)
        c, s = math.cos(a), math.sin(a)
        y, z = y * c - z * s, y * s + z * c
    if ry_deg:
        a = math.radians(ry_deg)
        c, s = math.cos(a), math.sin(a)
        x, z = x * c + z * s, -x * s + z * c
    if rz_deg:
        a = math.radians(rz_deg)
        c, s = math.cos(a), math.sin(a)
        x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


def parse_obj(path: str, target_extent: float, rot_deg, max_tris: int = 18000):
    positions = []
    uvs = []
    normals = []
    faces = []

    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                if len(parts) >= 3:
                    uvs.append((float(parts[1]), 1.0 - float(parts[2])))
            elif line.startswith("vn "):
                parts = line.split()
                if len(parts) >= 4:
                    normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                idx = []
                for tok in toks:
                    sp = tok.split("/")
                    vi = int(sp[0]) - 1 if sp[0] else -1
                    if vi < 0:
                        vi = len(positions) + vi + 1
                    ti = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else -1
                    if ti < -1:
                        ti = len(uvs) + ti + 1
                    ni = int(sp[2]) - 1 if len(sp) > 2 and sp[2] else -1
                    if ni < -1:
                        ni = len(normals) + ni + 1
                    idx.append((vi, ti, ni))
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))

    if not positions or not faces:
        raise RuntimeError(f"Empty OBJ: {path}")

    rx, ry, rz = rot_deg
    rpos = [rot_vec(p, rx, ry, rz) for p in positions]
    rnrm = [rot_vec(n, rx, ry, rz) for n in normals]

    xs = [p[0] for p in rpos]
    ys = [p[1] for p in rpos]
    zs = [p[2] for p in rpos]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    dx, dy, dz = max_x - min_x, max_y - min_y, max_z - min_z
    extent = max(dx, dy, dz, 1e-5)
    sc = target_extent / extent

    # Uniform decimation stride only if a model exceeds max_tris (keeps disk & GPU tiny)
    stride = max(1, len(faces) // max_tris) if len(faces) > max_tris else 1
    out_verts = []
    for fi in range(0, len(faces), stride):
        tri = faces[fi]
        pts = []
        ok = True
        for vi, ti, ni in tri:
            if vi < 0 or vi >= len(rpos):
                ok = False
                break
            p = rpos[vi]
            pts.append(((p[0] - cx) * sc, (p[1] - cy) * sc, (p[2] - cz) * sc))
        if not ok:
            continue
        # Fallback flat face normal when OBJ omits vn
        ax, ay, az = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]
        bx, by, bz = pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2]
        fnx, fny, fnz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        fl = math.sqrt(fnx * fnx + fny * fny + fnz * fnz)
        if fl > 1e-7:
            fn = (fnx / fl, fny / fl, fnz / fl)
        else:
            fn = (0.0, 1.0, 0.0)
        for k, (vi, ti, ni) in enumerate(tri):
            px, py, pz = pts[k]
            if 0 <= ni < len(rnrm):
                nx, ny, nz = rnrm[ni]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nl > 1e-6:
                    nx, ny, nz = nx / nl, ny / nl, nz / nl
                else:
                    nx, ny, nz = fn
            else:
                nx, ny, nz = fn
            if 0 <= ti < len(uvs):
                u, v = uvs[ti]
            else:
                u, v = 0.5, 0.5
            out_verts.append((px, py, pz, nx, ny, nz, u, v, 1.0, 1.0, 1.0, 0.0))

    return out_verts, (dx * sc, dy * sc, dz * sc), len(faces)


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    all_verts = []
    ranges = []

    for mid, name, obj_url, diff_url, em_url, extent, rot_deg, tex_sz in SHIPS:
        raw_obj = os.path.join(TMP_DIR, f"{mid}_{name}.obj")
        print(f"[{mid:02d}] Fetching {name}...")
        download(obj_url, raw_obj)
        verts, dims, raw_tris = parse_obj(raw_obj, extent, rot_deg)
        first = len(all_verts)
        all_verts.extend(verts)
        ranges.append((first, len(verts)))
        print(f"     tris={raw_tris} -> packed_verts={len(verts)} dims=({dims[0]:.1f}, {dims[1]:.1f}, {dims[2]:.1f})")

        if diff_url:
            ext = os.path.splitext(diff_url)[1]
            raw_tex = os.path.join(TMP_DIR, f"{mid}_{name}_diff{ext}")
            download(diff_url, raw_tex)
            convert_tex(raw_tex, os.path.join(TEX_DIR, f"ship_{mid}.jpg"), tex_sz)
        if em_url:
            ext = os.path.splitext(em_url)[1]
            raw_em = os.path.join(TMP_DIR, f"{mid}_{name}_em{ext}")
            download(em_url, raw_em)
            convert_tex(raw_em, os.path.join(TEX_DIR, f"ship_{mid}_em.jpg"), tex_sz)

    for fname, url, sz in PLANET_TEXTURES:
        raw_p = os.path.join(TMP_DIR, fname)
        print(f"[PL] Fetching {fname}...")
        download(url, raw_p)
        convert_tex(raw_p, os.path.join(TEX_DIR, fname), sz)

    # Write compact binary pack: assets/ships.eawm
    out_path = os.path.join(ASSETS_DIR, "ships.eawm")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x4D574145, 1, len(ranges), len(all_verts)))
        for first, count in ranges:
            f.write(struct.pack("<2I", first, count))
        for v in all_verts:
            f.write(struct.pack("<12f", *v))

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    total_mb = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(ASSETS_DIR)
        for fn in fns
    ) / (1024 * 1024)
    print(f"Done! Wrote {out_path} ({len(all_verts)} verts) | total assets/ = {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
