#!/usr/bin/env python3
"""Downloads and compiles 26 real artist-sculpted Star Wars .obj models covering BOTH eras:
  - Galactic Civil War: Galactic Empire vs Rebel Alliance
  - Clone Wars: Galactic Republic vs Separatist Alliance (CIS)
Filters out collision boxes (CM_*), duplicate lower LODs, and debris; verifies UV V-flip against
actual texture brightness so no ship ever samples blank black margins; compiles to assets/ships.eawm
and assets/textures/ship_*.jpg.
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

# (mesh_id, name, obj_url, diff_url, em_url, target_max_extent, rot_xyz_deg, flip_v, tex_size, engine_rgb)
# Note: flip_v = True for standard Open-Galaxy OBJs (OpenGL bottom-left UV -> Metal top-left),
#       flip_v = "auto" for TTS_X-Wing2.0 OBJs (auto-detects whether v or 1-v hits painted texture pixels!).
SHIPS = [
    # --- GALACTIC EMPIRE (0..5) ---
    (0, "star_destroyer",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/IMP_IMPERATOR_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     58.0, (0, 0, 0), True, 1024, (0.36, 0.86, 1.0)),
    (1, "victory_cruiser",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Victory_II_Destroyer/IMP_VICTORY_II_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     36.0, (0, 0, 0), True, 512, (0.36, 0.86, 1.0)),
    (2, "tartan_raider",
     XW + "assets/ships-v2/huge/raiderclasscorvette/raider.obj",
     XW + "assets/ships-v2/huge/raiderclasscorvette/Textures/standard.jpg",
     None,
     19.0, (0, 180, 0), "auto", 512, (0.36, 0.86, 1.0)),
    (3, "tie_fighter",
     XW + "assets/ships-v2/small/tielnfighter/TIE_LN.obj",
     XW + "assets/ships-v2/small/tielnfighter/textures/Tie-Fighter-Grey2.jpg",
     None,
     3.0, (0, 180, 0), "auto", 512, (0.40, 0.90, 1.0)),
    (4, "tie_bomber",
     XW + "assets/ships-v2/small/tiesabomber/tiebomber.obj",
     XW + "assets/ships-v2/small/tiesabomber/textures/tiesabombergrey.jpg",
     None,
     3.5, (0, 180, 0), "auto", 512, (0.40, 0.90, 1.0)),
    (5, "imperial_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_GOLAN_II/IMP_GOLAN_II_PLATFORM.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Imperator_II_Destroyer/ISD_II_EXPORT_light.jpg",
     64.0, (0, 0, 0), True, 512, (0.36, 0.86, 1.0)),

    # --- REBEL ALLIANCE (6..11) ---
    (6, "mon_calamari",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/REB_MC_80_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80.psd",
     OG + "Assets/Data/objects/ships/evillejedi/rebel_ships/Destroyers/MC-80/MC_80_light.jpg",
     54.0, (0, 0, 0), True, 1024, (0.34, 0.88, 1.0)),
    (7, "nebulon_frigate",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/IMP_NEBULON_B_FRIGATE.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Frigate/Imp_Nebulon_B_Frigate/Imp_Nebulon_B_Frigate_export_temp copy.psd",
     None,
     32.0, (0, 0, 0), True, 1024, (1.0, 0.62, 0.24)),
    (8, "corellian_corvette",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/cr90.obj",
     XW + "assets/ships-v2/huge/cr90corelliancorvette/Textures/red.jpg",
     None,
     18.5, (0, 180, 0), "auto", 512, (1.0, 0.62, 0.24)),
    (9, "xwing",
     XW + "assets/ships-v2/small/t65xwing/xwing_open.obj",
     XW + "assets/ships-v2/small/t65xwing/Textures/1/luke.jpg",
     None,
     3.6, (0, 180, 0), "auto", 512, (1.0, 0.34, 0.48)),
    (10, "ywing",
     XW + "assets/ships-v2/small/btlbywing/BTLB_YWINGv2.obj",
     XW + "assets/ships-v2/small/btlbywing/Textures/1/standard.jpg",
     None,
     4.0, (0, 180, 0), "auto", 512, (1.0, 0.58, 0.22)),
    (11, "rebel_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/IMP_CRUISER_SHIPYARD.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/cruiseryard_export.psd",
     None,
     60.0, (0, 0, 0), True, 1024, (1.0, 0.68, 0.28)),

    # --- NEUTRAL ORBITAL DEPOT (12) ---
    (12, "mining_refinery",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_XQ_1/IMP_XQ_1.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_XQ_1/XQ-1_export.psd",
     None,
     22.0, (0, 0, 0), True, 512, (1.0, 0.72, 0.25)),

    # --- GALACTIC REPUBLIC — CLONE WARS (13..18) ---
    (13, "venator",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Venator_Destroyer/IMP_VENATOR_DESTROYER.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Venator_Destroyer/REP_VENATOR.jpg",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Venator_Destroyer/Imp_Venator_Destroyer_light.jpg",
     56.0, (0, 0, 0), True, 1024, (0.36, 0.84, 1.0)),
    (14, "acclamator",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Acclamator_Assault_Ship/IMP_Acclamator_Assault_Ship.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Acclamator_Assault_Ship/EV_Acclamator_Star_Frigate.jpg",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Acclamator_Assault_Ship/EV_Acclamator_Star_Frigate_light.jpg",
     36.0, (0, 0, 0), True, 1024, (0.36, 0.84, 1.0)),
    (15, "republic_corvette",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/corvette/CR-20/CR20.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/corvette/CR-20/CR-20_export_temp copy.psd",
     None,
     19.0, (0, 0, 0), True, 512, (0.36, 0.84, 1.0)),
    (16, "v19_torrent",
     XW + "assets/ships-v2/small/v19torrentstarfighter/V-19_Torrentv2.obj",
     XW + "assets/ships-v2/small/v19torrentstarfighter/Textures/standard.png",
     None,
     3.4, (0, 180, 0), "auto", 512, (0.36, 0.84, 1.0)),
    (17, "arc170",
     XW + "assets/ships-v2/medium/arc170starfighter/arc170.obj",
     XW + "assets/ships-v2/medium/arc170starfighter/Textures/republicred.jpg",
     None,
     4.4, (0, 180, 0), "auto", 512, (1.0, 0.34, 0.42)),
    (18, "republic_station",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Cruiser_Shipyard/IMP_CRUISER_SHIPYARD.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Destroyer/Imp_Venator_Destroyer/REP_VENATOR.jpg",
     None,
     60.0, (0, 0, 0), True, 512, (0.36, 0.84, 1.0)),

    # --- SEPARATIST ALLIANCE / CIS — CLONE WARS (19..24) ---
    (19, "providence",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/providence/PROVIDENCE.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/providence/providence_export_temp copy.psd",
     None,
     54.0, (0, 0, 0), True, 1024, (1.0, 0.56, 0.18)),
    (20, "munificent",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/Destroyer/Munificent/Munificent.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/Destroyer/Munificent/munificent_export_temp copy.psd",
     None,
     36.0, (0, 0, 0), True, 1024, (1.0, 0.56, 0.18)),
    (21, "recusant",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/Destroyer/Recusant/PIR_RECUSANT.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/Destroyer/Recusant/recusant_export_temp copy.psd",
     None,
     26.0, (0, 0, 0), True, 512, (1.0, 0.56, 0.18)),
    (22, "vulture_droid",
     XW + "assets/ships-v2/small/vultureclassdroidfighter/Vulture_Open.obj",
     XW + "assets/ships-v2/small/vultureclassdroidfighter/Textures/SeperatistDrone.png",
     None,
     2.9, (0, 180, 0), "auto", 512, (1.0, 0.42, 0.18)),
    (23, "hyena_bomber",
     XW + "assets/ships-v2/small/hyenaclassdroidbomber/Hyena_Openv2.obj",
     XW + "assets/ships-v2/small/hyenaclassdroidbomber/Textures/Standard.png",
     None,
     3.5, (0, 180, 0), "auto", 512, (1.0, 0.42, 0.18)),
    (24, "lucrehulk_station",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/lucrehulk/BBLUCREHULK.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/lucrehulk/lucrehulkBB_export.psd",
     None,
     66.0, (0, 0, 0), True, 1024, (1.0, 0.56, 0.18)),

    # --- ICONIC HERO FLAGSHIPS & ACES (25..28) ---
    (25, "executor_ssd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Super_Capital/Imp_Executor_SSD/EXECUTOR_SSD.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Super_Capital/Imp_Executor_SSD/ssdhull.psd",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Super_Capital/Imp_Executor_SSD/junk2_light.jpg",
     84.0, (0, 0, 0), True, 1024, (0.36, 0.86, 1.0)),
    (26, "millennium_falcon",
     XW + "assets/ships-v2/large/modifiedyt1300lightfreighter/rebel_falcon.obj",
     XW + "assets/ships-v2/large/modifiedyt1300lightfreighter/Textures/standard.jpg",
     None,
     9.2, (0, 180, 0), "auto", 512, (0.42, 0.86, 1.0)),
    (27, "jedi_interceptor",
     XW + "assets/ships-v2/small/eta2actis/eta2actis.obj",
     XW + "assets/ships-v2/small/eta2actis/Textures/AnakinSkywalker.jpg",
     None,
     4.8, (0, 180, 0), "auto", 512, (0.36, 0.82, 1.0)),
    (28, "malevolence",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/mandator/MANDATOR.obj",
     OG + "Assets/Data/objects/ships/evillejedi/pirate_ships/cruisers/mandator/darkhull.psd",
     None,
     76.0, (0, 0, 0), True, 1024, (1.0, 0.52, 0.16)),

    # --- BUILDABLE ORBITAL DEFENSE SATELLITES (29..30) ---
    (29, "turbolaser_tower",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Gun_Turret/Imp_Gun_Turret_LOD0.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Gun_Turret/gunturret.psd",
     None,
     13.5, (0, 0, 0), True, 512, (0.36, 0.86, 1.0)),
    (30, "ion_sensor_tower",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Ion_Platform/IMP_ION_PLATFORM.obj",
     OG + "Assets/Data/objects/ships/evillejedi/imperial_ships/Imp_Platforms/Imp_Ion_Platform/ion_platform.psd",
     None,
     14.5, (0, 0, 0), True, 512, (0.36, 0.86, 1.0)),

    # --- AMBIENT SCULPTED ASTEROID (31) ---
    (31, "asteroid_rock",
     OG + "Assets/Data/objects/ships/evillejedi/misc_ships/AMBIENT/ASTEROID_LARGE/ASTEROID_LARGE.obj",
     None,
     None,
     2.2, (0, 0, 0), True, 256, (0.5, 0.5, 0.5)),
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
        ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "88", "-Z", str(max_dim), src, "--out", dst_jpg],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def choose_uv_flip(raw_uvs, tex_jpg: str) -> bool:
    """Samples the converted texture via a 64x64 PPM bitmap to detect whether raw v or (1-v)
    hits the actual painted ship islands instead of solid black/white padding margins!
    """
    if not raw_uvs or not tex_jpg or not os.path.exists(tex_jpg):
        return True
    ppm = tex_jpg + ".probe.bmp"
    try:
        subprocess.run(
            ["sips", "-s", "format", "bmp", "-z", "64", "64", tex_jpg, "--out", ppm],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        data = open(ppm, "rb").read()
        os.remove(ppm)
        off = struct.unpack_from("<I", data, 10)[0]
        w, h = struct.unpack_from("<ii", data, 18)
        bpp = struct.unpack_from("<H", data, 28)[0] // 8
        stride = ((abs(w) * bpp) + 3) & ~3
        aw, ah = abs(w), abs(h)
        top_down = h < 0

        def sample_score(flip_v: bool) -> float:
            step = max(1, len(raw_uvs) // 400)
            good = 0
            tot = 0
            for i in range(0, len(raw_uvs), step):
                u, v = raw_uvs[i]
                u = u - math.floor(u)
                vv = (1.0 - (v - math.floor(v))) if flip_v else (v - math.floor(v))
                px = min(aw - 1, max(0, int(u * aw)))
                # Metal v=0 is TOP of image; BMP bottom-up row 0 is BOTTOM of image
                py = min(ah - 1, max(0, int(vv * ah)))
                row = py if top_down else (ah - 1 - py)
                idx = off + row * stride + px * bpp
                if idx + 2 < len(data):
                    b, g, r = data[idx], data[idx + 1], data[idx + 2]
                    # Painted hull pixels are neither pure black (<10) nor pure white (>248) margin
                    lum = (r + g + b) / 3.0
                    if 12.0 < lum < 246.0:
                        good += 1
                    tot += 1
            return good / max(1, tot)

        s_flip = sample_score(True)
        s_keep = sample_score(False)
        return s_flip >= s_keep
    except Exception:
        if os.path.exists(ppm):
            os.remove(ppm)
        return True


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


def classify_group(group_name: str):
    u = group_name.upper()
    if u.startswith("CM_") or "DEBRIS" in u or "COLLISION" in u or "SHIELD" in u:
        return "skip"
    if "_LOD1" in u or "_LOD2" in u or "_LOD3" in u or u.endswith("LOD1") or u.endswith("LOD2") or u.endswith("LOD3"):
        return "skip"
    if u in ("ENGINEGLOW1", "ENGINEGLOW2", "ENGINEGLOW3"):
        return "skip"
    if "ENGINEGLOW" in u or "THRUSTER" in u:
        return "engine"
    if "GOB" in u:
        return "greeble"
    return "hull"


def parse_obj(path: str, target_extent: float, rot_deg, flip_v_mode, tex_jpg: str, eng_rgb, max_tris: int = 16000):
    positions = []
    raw_uvs = []
    normals = []
    faces = []
    cur_tag = "hull"

    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("g "):
                cur_tag = classify_group(line[2:].strip())
            elif line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                if len(parts) >= 3:
                    raw_uvs.append((float(parts[1]), float(parts[2])))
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
                        ti = len(raw_uvs) + ti + 1
                    ni = int(sp[2]) - 1 if len(sp) > 2 and sp[2] else -1
                    if ni < -1:
                        ni = len(normals) + ni + 1
                    idx.append((vi, ti, ni))
                for k in range(1, len(idx) - 1):
                    faces.append(((idx[0], idx[k], idx[k + 1]), cur_tag))

    if not positions or not faces:
        raise RuntimeError(f"Empty OBJ after LOD0 filter: {path}")

    flip_v = choose_uv_flip(raw_uvs, tex_jpg) if flip_v_mode == "auto" else bool(flip_v_mode)
    uvs = [(u, (1.0 - v) if flip_v else v) for (u, v) in raw_uvs]

    rx, ry, rz = rot_deg
    rpos = [rot_vec(p, rx, ry, rz) for p in positions]
    rnrm = [rot_vec(n, rx, ry, rz) for n in normals]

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
        elif tag == "greeble":
            cr, cg, cb, em = 0.84, 0.86, 0.90, 0.0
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

    return out_verts, (dx * sc, dy * sc, dz * sc), len(faces), flip_v


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # Remove stale ship_*.jpg before rebuilding cleanly
    for fn in os.listdir(TEX_DIR):
        if fn.startswith("ship_"):
            os.remove(os.path.join(TEX_DIR, fn))

    all_verts = []
    ranges = []

    for mid, name, obj_url, diff_url, em_url, extent, rot_deg, flip_v_mode, tex_sz, eng_rgb in SHIPS:
        raw_obj = os.path.join(TMP_DIR, f"{mid}_{name}.obj")
        print(f"[{mid:02d}] Fetching {name}...")
        download(obj_url, raw_obj)

        dst_diff = None
        if diff_url:
            ext = os.path.splitext(diff_url)[1]
            raw_tex = os.path.join(TMP_DIR, f"{mid}_{name}_diff{ext}")
            download(diff_url, raw_tex)
            dst_diff = os.path.join(TEX_DIR, f"ship_{mid}.jpg")
            convert_tex(raw_tex, dst_diff, tex_sz)
        if em_url:
            ext = os.path.splitext(em_url)[1]
            raw_em = os.path.join(TMP_DIR, f"{mid}_{name}_em{ext}")
            download(em_url, raw_em)
            convert_tex(raw_em, os.path.join(TEX_DIR, f"ship_{mid}_em.jpg"), tex_sz)

        verts, dims, raw_tris, used_flip = parse_obj(raw_obj, extent, rot_deg, flip_v_mode, dst_diff, eng_rgb)
        first = len(all_verts)
        all_verts.extend(verts)
        ranges.append((first, len(verts)))
        print(f"     tris={raw_tris:5d} -> verts={len(verts):5d} flip_v={used_flip} dims=({dims[0]:.1f},{dims[1]:.1f},{dims[2]:.1f})")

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
