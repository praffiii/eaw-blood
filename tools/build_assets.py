#!/usr/bin/env python3
"""Downloads and compiles real artist-sculpted Star Wars .obj models (filtering out collision boxes
and duplicate LODs, keeping pure LOD0 + greebles + glowing engine cores) and 2K planet/hull textures
into assets/ships.eawm and assets/textures/*.jpg for eaw-blood.
"""
import math
import os
import shutil
import struct
import subprocess
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT, "assets")
TEX_DIR = os.path.join(ASSETS_DIR, "textures")
TMP_DIR = "/tmp/eaw_blood_raw"

OG = "https://raw.githubusercontent.com/MichaelEGA/Open-Galaxy/main/"
XW = "https://raw.githubusercontent.com/JohnnyCheese/TTS_X-Wing2.0/master/"
OS = "https://raw.githubusercontent.com/Ocdeed/Opensky/main/public/textures/"

# (mesh_id, name, obj_url, diff_url, em_url, target_max_extent, rot_xyz_deg, tex_size, engine_rgb)
SHIPS = [
    (0, "star_destroyer",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/IMP_IMPERATOR_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     46.0, (0, 0, 0), 1024, (0.36, 0.86, 1.0)),
    (1, "victory_cruiser",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Victory_II_Destroyer/IMP_VICTORY_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     30.0, (0, 0, 0), 512, (0.36, 0.86, 1.0)),
    (2, "tartan_lancer",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Lancer_Frigate/LANCER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Lancer_Frigate/Imp_Lancer_Frigate_LOD0.psd",
     None,
     17.0, (0, 0, 0), 512, (0.36, 0.86, 1.0)),
    (3, "tie_fighter",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Fighter/tie.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Fighter/IMP_TIE_FIGHTER_EXPORT copy-RGB.jpg",
     None,
     5.2, (0, 0, 0), 512, (0.40, 0.90, 1.0)),
    (4, "tie_bomber",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Bomber/TIE_BOMBER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Fighters/Imp_TIE_Bomber/TIEBOMBER.psd",
     None,
     6.0, (0, 0, 0), 512, (0.40, 0.90, 1.0)),
    (5, "imperial_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_GOLAN_II/IMP_GOLAN_II_PLATFORM.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     54.0, (0, 0, 0), 512, (0.36, 0.86, 1.0)),
    (6, "mon_calamari",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/REB_MC_80_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80.psd",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80_light.jpg",
     44.0, (0, 0, 0), 1024, (0.34, 0.88, 1.0)),
    (7, "nebulon_frigate",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/IMP_NEBULON_B_FRIGATE.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/Imp_Nebulon_B_Frigate_export_temp copy.psd",
     None,
     28.0, (0, 0, 0), 1024, (1.0, 0.62, 0.24)),
    (8, "corellian_corvette",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/cr90.obj",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/Textures/red.jpg",
     None,
     16.5, (0, 180, 0), 512, (1.0, 0.62, 0.24)),
    (9, "xwing",
     XW + "assets/ships-v2/small/t65xwing/xwing_open.obj",
     XW + "assets/ships-v2/small/t65xwing/Textures/1/luke.jpg",
     None,
     6.0, (0, 180, 0), 512, (1.0, 0.34, 0.48)),
    (10, "ywing",
     XW + "assets/ships-v2/small/btlbywing/BTLB_YWINGv2.obj",
     XW + "assets/ships-v2/small/btlbywing/Textures/1/standard.jpg",
     None,
     6.6, (0, 180, 0), 512, (1.0, 0.58, 0.22)),
    (11, "rebel_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/IMP_CRUISER_SHIPYARD.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/cruiseryard_export.psd",
     None,
     52.0, (0, 0, 0), 1024, (1.0, 0.68, 0.28)),
    # 12: Real sculpted orbital Tibanna mining platform (replaces old blocky cube!)
    (12, "mining_refinery",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Utility/Imp_Mole_Miner/IMP_MOLE_MINER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/cruiseryard_export.psd",
     None,
     22.0, (0, 0, 0), 512, (1.0, 0.72, 0.25)),
    # 13: Real sculpted Star Wars asteroid rock
    (13, "asteroid_rock",
     OG + "Assets/Data/objects/ships/evillejedi/misc_ships/AMBIENT/ASTEROID_LARGE/ASTEROID_LARGE.obj",
     None,
     None,
     2.2, (0, 0, 0), 256, (0.5, 0.5, 0.5)),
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
        ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "86", "-Z", str(max_dim), src, "--out", dst_jpg],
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


def classify_group(group_name: str, mesh_id: int):
    """Returns ('skip' | 'hull' | 'solar' | 'engine' | 'greeble') for an OBJ group name.
    Strips collision boxes (CM_*), duplicate lower LODs (LOD1/2/3), debris chunks, and extra EngineGlow copies!
    """
    u = group_name.upper()
    # Skip invisible collision shells, debris, and duplicate low-poly LODs
    if u.startswith("CM_") or "DEBRIS" in u:
        return "skip"
    if "_LOD1" in u or "_LOD2" in u or "_LOD3" in u or u.endswith("LOD1") or u.endswith("LOD2") or u.endswith("LOD3"):
        return "skip"
    if u in ("ENGINEGLOW1", "ENGINEGLOW2", "ENGINEGLOW3"):
        return "skip"
    # Keep blazing engine plasma glow cones!
    if "ENGINEGLOW" in u or "THRUSTER" in u:
        return "engine"
    # TIE Fighter & TIE Bomber solar wing panels -> glossy dark carbon-black ribbed solar cells!
    if "PANEL" in u and mesh_id in (3, 4):
        return "solar"
    # Superstructure greebles / goblins
    if "GOB" in u:
        return "greeble"
    return "hull"


def parse_obj(path: str, mesh_id: int, target_extent: float, rot_deg, eng_rgb, max_tris: int = 20000):
    positions = []
    uvs = []
    normals = []
    faces = [] # (tri, mat_tag)
    cur_group = "(root)"
    cur_tag = "hull"

    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("g "):
                cur_group = line[2:].strip()
                cur_tag = classify_group(cur_group, mesh_id)
            elif line.startswith("v "):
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
                if cur_tag == "skip":
                    continue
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
                    faces.append(((idx[0], idx[k], idx[k + 1]), cur_tag))

    if not positions or not faces:
        raise RuntimeError(f"Empty OBJ after LOD0 filter: {path}")

    rx, ry, rz = rot_deg
    rpos = [rot_vec(p, rx, ry, rz) for p in positions]
    rnrm = [rot_vec(n, rx, ry, rz) for n in normals]

    # Compute bounding box strictly from KEPT faces (not stripped collision boxes!)
    used_vi = set()
    for tri, _ in faces:
        for vi, _, _ in tri:
            if 0 <= vi < len(rpos):
                used_vi.add(vi)
    xs = [rpos[i][0] for i in used_vi]
    ys = [rpos[i][1] for i in used_vi]
    zs = [rpos[i][2] for i in used_vi]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    dx, dy, dz = max_x - min_x, max_y - min_y, max_z - min_z
    extent = max(dx, dy, dz, 1e-5)
    sc = target_extent / extent

    stride = max(1, len(faces) // max_tris) if len(faces) > max_tris else 1
    out_verts = []
    for fi in range(0, len(faces), stride):
        tri, tag = faces[fi]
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

        ax, ay, az = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]
        bx, by, bz = pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2]
        fnx, fny, fnz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        fl = math.sqrt(fnx * fnx + fny * fny + fnz * fnz)
        fn = (fnx / fl, fny / fl, fnz / fl) if fl > 1e-7 else (0.0, 1.0, 0.0)

        if tag == "engine":
            cr, cg, cb, em = eng_rgb[0], eng_rgb[1], eng_rgb[2], 4.2
        elif tag == "solar":
            # Glossy dark carbon-black photovoltaic solar wing panels (no blurry grey cardboard!)
            cr, cg, cb, em = 0.06, 0.08, 0.12, -1.0
        elif tag == "greeble":
            cr, cg, cb, em = 0.78, 0.81, 0.86, 0.0
        else:
            cr, cg, cb, em = 1.0, 1.0, 1.0, 0.0

        for k, (vi, ti, ni) in enumerate(tri):
            px, py, pz = pts[k]
            if 0 <= ni < len(rnrm):
                nx, ny, nz = rnrm[ni]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = (nx / nl, ny / nl, nz / nl) if nl > 1e-6 else fn
            else:
                nx, ny, nz = fn
            if 0 <= ti < len(uvs):
                u, v = uvs[ti]
            else:
                u, v = 0.5, 0.5
            out_verts.append((px, py, pz, nx, ny, nz, u, v, cr, cg, cb, em))

    return out_verts, (dx * sc, dy * sc, dz * sc), len(faces)


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    all_verts = []
    ranges = []

    for mid, name, obj_url, diff_url, em_url, extent, rot_deg, tex_sz, eng_rgb in SHIPS:
        raw_obj = os.path.join(TMP_DIR, f"{mid}_{name}.obj")
        print(f"[{mid:02d}] Fetching {name}...")
        download(obj_url, raw_obj)
        verts, dims, raw_tris = parse_obj(raw_obj, mid, extent, rot_deg, eng_rgb)
        first = len(all_verts)
        all_verts.extend(verts)
        ranges.append((first, len(verts)))
        print(f"     clean LOD0 tris={raw_tris} -> verts={len(verts)} dims=({dims[0]:.1f}, {dims[1]:.1f}, {dims[2]:.1f})")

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

    # Also keep cloud map from Opensky for realistic swirling atmospheric cloud layer over Endor/Naboo
    raw_clouds = os.path.join(TMP_DIR, "planet_clouds.jpg")
    download(OS + "2k_earth_clouds.jpg", raw_clouds)
    convert_tex(raw_clouds, os.path.join(TEX_DIR, "planet_clouds.jpg"), 1024)

    out_path = os.path.join(ASSETS_DIR, "ships.eawm")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x4D574145, 2, len(ranges), len(all_verts)))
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
    print(f"Done! Wrote {out_path} ({len(ranges)} meshes, {len(all_verts)} verts) | total assets/ = {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
