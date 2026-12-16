"""Extract and assemble all available Fish, FishWarrior, Skin, Equipment, Wing,
and Boss/Monster assets from the Unity AssetRipper dump in ``Game assets/``.

Usage (from project root):
    python -I tools/extract_and_assemble_fish.py
    python -I tools/extract_and_assemble_fish.py --export-parts

Outputs into ``extracted-assets/``:
    ca-giong/assembled/     2D rigged fish assembled from Texture2D + Sprite + GLB
    ca-giong/cards/         Pre-assembled full fish PNGs (memoryfish/cards)
    ca-giong/parts/         Fish breeding parts, ingredients, and pet icons
    ngu-chien/full/         Pre-assembled full-armor Fish Warriors (5 elements)
    ngu-chien/assembled/    2D rigged Fish Warriors (classic + HD remasters)
    ngu-chien/skins/        Assembled Dragon1 (1..5), Snake1 (1..5), and TuaRua skins
    ngu-chien/elements/     5 element icons (Kim/Moc/Thuy/Hoa/Tho)
    trang-bi/icons/         Deduplicated equipment/skin/jadeseal icons
    trang-bi/wearable/      Cropped wearable helmets/plackarts/weapons + 7 assembled wings
    boss-quai/              Assembled aquatic bosses & dungeon creatures
    previews/               4 contact sheets for visual QA
    manifest.json           Machine-readable inventory of all extracted assets
    README.md               Human-readable summary & coverage notes
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Iterable

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ASSETS = os.path.join(ROOT, "Game assets", "Assets")
TEX_DIR = os.path.join(SRC_ASSETS, "Texture2D")
SPRITE_DIR = os.path.join(SRC_ASSETS, "Sprite")
RES_DIR = os.path.join(SRC_ASSETS, "Resources")
OUT_DIR = os.path.join(ROOT, "extracted-assets")

try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    FONT_SM = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 11)
except OSError:
    FONT = ImageFont.load_default()
    FONT_SM = FONT


@dataclass
class SpriteInfo:
    name: str
    tex_key: tuple[str, int]
    rect_x: float
    rect_y: float
    rect_w: float
    rect_h: float
    tr_x: int
    tr_y: int
    tr_w: int
    tr_h: int
    off_x: float
    off_y: float
    piv_x: float
    piv_y: float
    ppu: float
    boned: int


def load_all_sprites() -> dict[tuple[str, int], list[SpriteInfo]]:
    """Index all Sprite/*.json files by (m_Collection, m_PathID)."""
    by_key: dict[tuple[str, int], list[SpriteInfo]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(SPRITE_DIR, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        rd = d.get("m_RD", {})
        tex = rd.get("m_Texture", {})
        col = tex.get("m_Collection", "")
        pid = int(tex.get("m_PathID", 0))
        rect = d.get("m_Rect", {})
        tr = rd.get("m_TextureRect", {})
        off = rd.get("m_TextureRectOffset", {})
        piv = d.get("m_Pivot", {})
        info = SpriteInfo(
            name=d.get("m_Name", ""),
            tex_key=(col, pid),
            rect_x=float(rect.get("m_X", 0)),
            rect_y=float(rect.get("m_Y", 0)),
            rect_w=float(rect.get("m_Width", 0)),
            rect_h=float(rect.get("m_Height", 0)),
            tr_x=int(round(tr.get("m_X", 0))),
            tr_y=int(round(tr.get("m_Y", 0))),
            tr_w=int(round(tr.get("m_Width", 0))),
            tr_h=int(round(tr.get("m_Height", 0))),
            off_x=float(off.get("m_X", 0)),
            off_y=float(off.get("m_Y", 0)),
            piv_x=float(piv.get("m_X", 0.5)),
            piv_y=float(piv.get("m_Y", 0.5)),
            ppu=float(d.get("m_PixelsToUnits", 100) or 100),
            boned=len(d.get("m_Bones", [])),
        )
        by_key[(col, pid)].append(info)
    return by_key


def read_glb_nodes(glb_rel: str) -> list[dict]:
    """Read the glTF JSON chunk from an AssetRipper hierarchy .glb file."""
    path = os.path.join(SRC_ASSETS, glb_rel)
    with open(path, "rb") as fh:
        data = fh.read()
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    if chunk_type != 0x4E4F534A:
        raise ValueError(f"Unexpected glTF chunk type in {glb_rel}")
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    return gltf.get("nodes", [])


def node_transform_unity(node: dict) -> tuple[float, float, float, float, float]:
    """Convert glTF node transform (negated-X) back to Unity 2D (tx, ty, rad, sx, sy)."""
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    tx = -float(t[0])
    ty = float(t[1])
    rad = 2.0 * math.atan2(-float(r[2]), float(r[3]))
    sx = float(s[0])
    sy = float(s[1])
    return tx, ty, rad, sx, sy


def mat_local(node: dict) -> tuple[float, float, float, float, float, float]:
    """Build 2D affine matrix (a, b, tx, c, d, ty) in Unity coords from a glTF node."""
    tx, ty, rad, sx, sy = node_transform_unity(node)
    cs, sn = math.cos(rad), math.sin(rad)
    return (sx * cs, -sy * sn, tx, sx * sn, sy * cs, ty)


def mat_mul(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, tx1, c1, d1, ty1 = m1
    a2, b2, tx2, c2, d2, ty2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        a1 * tx2 + b1 * ty2 + tx1,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        c1 * tx2 + d1 * ty2 + ty1,
    )


def mat_decompose(
    m: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float]:
    """Decompose 2D affine matrix (a, b, tx, c, d, ty) into (tx, ty, rad, sx, sy)."""
    a, b, tx, c, d, ty = m
    sx = math.hypot(a, c)
    sy = math.hypot(b, d)
    if a * d - b * c < 0:
        sx = -sx
    rad = math.atan2(c, a) if sx != 0 else 0.0
    return tx, ty, rad, sx, sy


def path_matrix(nodes: list[dict], start_idx: int, path_names: Iterable[str]) -> tuple[int, tuple[float, float, float, float, float, float]]:
    """Walk child names from start_idx and return (end_idx, composed_matrix)."""
    idx = start_idx
    mat = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    for nm in path_names:
        nxt = None
        for cid in nodes[idx].get("children", []):
            if nodes[cid].get("name") == nm:
                nxt = cid
                break
        if nxt is None:
            raise KeyError(f"Child '{nm}' not found under '{nodes[idx].get('name')}'")
        mat = mat_mul(mat, mat_local(nodes[nxt]))
        idx = nxt
    return idx, mat


def crop_sprite(tex_img: Image.Image, sp: SpriteInfo) -> tuple[Image.Image, float, float]:
    """Crop a sprite from a bottom-up Unity Texture2D and return (img, piv_x, piv_y) top-down."""
    W, H = tex_img.size
    x0 = max(0, sp.tr_x)
    y0 = max(0, H - sp.tr_y - sp.tr_h)
    x1 = min(W, x0 + sp.tr_w)
    y1 = min(H, y0 + sp.tr_h)
    crop = tex_img.crop((x0, y0, x1, y1))
    # Pivot inside the cropped PIL image (top-down coordinates)
    px = sp.rect_w * sp.piv_x - sp.off_x - (x0 - sp.tr_x)
    py = sp.tr_h - (sp.rect_h * sp.piv_y - sp.off_y) - (y0 - (H - sp.tr_y - sp.tr_h))
    return crop, px, py


def build_sprite_lookup(sprites: list[SpriteInfo]) -> dict[str, list[SpriteInfo]]:
    """Group sprites by m_Name, sorted deterministically for _1/_2 suffix matching."""
    grouped: dict[str, list[SpriteInfo]] = defaultdict(list)
    for sp in sprites:
        grouped[sp.name].append(sp)
    return grouped


def resolve_sprite_for_node(
    node_name: str,
    lookup: dict[str, list[SpriteInfo]],
    used_counts: dict[str, int],
) -> SpriteInfo | None:
    """Match a GLB child node name (including Unity's `_1`, `_2` duplicates) to a SpriteInfo."""
    if node_name in lookup:
        idx = used_counts[node_name]
        used_counts[node_name] += 1
        lst = lookup[node_name]
        return lst[min(idx, len(lst) - 1)]

    m = re.match(r"^(.*)_(\d+)$", node_name)
    if m:
        base, suf = m.group(1), int(m.group(2))
        if base in lookup:
            lst = lookup[base]
            # Try explicit suffix if <= len, else fall back cleanly
            idx = min(suf, len(lst) - 1) if suf < len(lst) else 0
            return lst[idx]
    return None


def crop_tight(img: Image.Image, pad: int = 8) -> Image.Image:
    """Crop an RGBA image tightly to non-transparent pixels with padding."""
    bbox = img.getchannel("A").getbbox()
    if bbox is None:
        return img
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(img.width, bbox[2] + pad)
    y1 = min(img.height, bbox[3] + pad)
    return img.crop((x0, y0, x1, y1))


def transform_and_paste(
    canvas: Image.Image,
    part_img: Image.Image,
    piv_x: float,
    piv_y: float,
    dest_x: float,
    dest_y: float,
    rad: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
) -> None:
    """Scale, rotate (CCW in Unity Y-up == CCW in PIL), and alpha-composite onto canvas."""
    if sx == 0 or sy == 0:
        return
    img = part_img
    if sx < 0:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        piv_x = img.width - piv_x
        sx = abs(sx)
    if sy < 0:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        piv_y = img.height - piv_y
        sy = abs(sy)

    if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
        nw = max(1, int(round(img.width * sx)))
        nh = max(1, int(round(img.height * sy)))
        img = img.resize((nw, nh), Image.LANCZOS)
        piv_x *= sx
        piv_y *= sy

    deg = math.degrees(rad)
    dx_center = piv_x - img.width / 2.0
    dy_center = piv_y - img.height / 2.0

    if abs(deg) > 1e-3:
        # PIL rotate(deg, expand=True) rotates CCW around image center
        # In Y-down coordinates, CCW rotation maps (dx, dy) -> (dx cos + dy sin, -dx sin + dy cos)
        c, s = math.cos(rad), math.sin(rad)
        rot_dx = dx_center * c + dy_center * s
        rot_dy = -dx_center * s + dy_center * c
        img = img.rotate(deg, resample=Image.BICUBIC, expand=True)
        piv_x = img.width / 2.0 + rot_dx
        piv_y = img.height / 2.0 + rot_dy

    px = int(round(dest_x - piv_x))
    py = int(round(dest_y - piv_y))
    canvas.alpha_composite(img, (px, py))


def find_rig_node(nodes: list[dict], rig_name: str, require_parts: Iterable[str] = ()) -> dict:
    """Locate the rig node inside a GLB by name (and optional required child names)."""
    req = set(require_parts)
    candidates = []
    for n in nodes:
        if n.get("name") == rig_name and n.get("children"):
            ch_names = {nodes[c].get("name", "") for c in n["children"]}
            if req.issubset(ch_names):
                candidates.append((len(ch_names), n))
    if not candidates:
        raise KeyError(f"Rig node '{rig_name}' (requiring {req}) not found")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def should_hide(name: str, hide_exact: set[str], hide_regex: list[re.Pattern]) -> bool:
    if name in hide_exact:
        return True
    return any(rx.match(name) for rx in hide_regex)


def assemble_equipped_warrior(
    glb_rel: str,
    body_tex_rel: str,
    body_key: tuple[str, int],
    body_path: tuple[str, ...],
    equip_layers: list[dict],
    all_sprites: dict[tuple[str, int], list[SpriteInfo]],
    *,
    hide_parts: Iterable[str] = (),
    hide_patterns: Iterable[str] = (),
    front_body_parts: Iterable[str] = (),
    world_ppu: float = 4.0,
    pad: int = 8,
) -> Image.Image:
    """Compose a 2D warrior body rig with HD wearable Helmet/Plackart/Weapon in Characters space."""
    nodes = read_glb_nodes(glb_rel)
    chars_idx = next(i for i, n in enumerate(nodes) if n.get("name") == "Characters" and n.get("children"))
    body_idx, body_mat = path_matrix(nodes, chars_idx, body_path)
    body_node = nodes[body_idx]
    body_tex = Image.open(os.path.join(SRC_ASSETS, body_tex_rel)).convert("RGBA")
    body_lookup = build_sprite_lookup(all_sprites[body_key])

    hide_exact = set(hide_parts)
    hide_rx = [re.compile(p) for p in hide_patterns]
    front_set = set(front_body_parts)
    used_counts: dict[str, int] = defaultdict(int)

    resolved_body = []
    for cid in body_node.get("children", []):
        cnode = nodes[cid]
        cname = cnode.get("name", "")
        if cname.startswith("bone_"):
            continue
        sp = resolve_sprite_for_node(cname, body_lookup, used_counts)
        if sp is None or should_hide(cname, hide_exact, hide_rx):
            continue
        m = mat_mul(body_mat, mat_local(cnode))
        resolved_body.append((cname, body_tex, sp, mat_decompose(m)))

    # PSB children are front-to-back -> reverse to back-to-front
    back_layers = [x for x in reversed(resolved_body) if x[0] not in front_set]
    front_layers = [x for x in reversed(resolved_body) if x[0] in front_set]

    eq_drawn = []
    for eq in equip_layers:
        eq_tex = Image.open(os.path.join(SRC_ASSETS, eq["tex"])).convert("RGBA")
        eq_sp = next(sp for sp in all_sprites[eq["key"]] if sp.name == eq["sprite"])
        if "pose" in eq:
            xform = eq["pose"]  # explicit (tx, ty, rad, sx, sy) in Characters space
        else:
            _, eq_mat = path_matrix(nodes, chars_idx, eq["path"])
            xform = mat_decompose(eq_mat)
        eq_drawn.append((eq["sprite"], eq_tex, eq_sp, xform))

    draw_seq = back_layers + eq_drawn + front_layers

    placements = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
    for _, tex_img, sp, (tx, ty, rad, sx, sy) in draw_seq:
        part_img, piv_x, piv_y = crop_sprite(tex_img, sp)
        if part_img.width == 0 or part_img.height == 0:
            continue
        dx = tx * world_ppu
        dy = -ty * world_ppu
        sc_x = sx * world_ppu / sp.ppu
        sc_y = sy * world_ppu / sp.ppu
        diag = math.hypot(part_img.width * abs(sc_x), part_img.height * abs(sc_y)) + 24
        min_x = min(min_x, dx - diag)
        min_y = min(min_y, dy - diag)
        max_x = max(max_x, dx + diag)
        max_y = max(max_y, dy + diag)
        placements.append((part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y))

    W = max(64, int(math.ceil(max_x - min_x)) + 40)
    H = max(64, int(math.ceil(max_y - min_y)) + 40)
    ox = -min_x + 20
    oy = -min_y + 20
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y in placements:
        transform_and_paste(canvas, part_img, piv_x, piv_y, dx + ox, dy + oy, rad, sc_x, sc_y)
    return crop_tight(canvas, pad=pad)


def _slice_alpha_islands(src_path: str, min_pixels: int = 40) -> list[Image.Image]:
    """Slice isolated non-transparent islands from an atlas image in memory."""
    im = Image.open(src_path).convert("RGBA")
    W, H = im.size
    alpha = im.getchannel("A").tobytes()
    visited = bytearray(W * H)
    src_px = im.load()
    parts: list[Image.Image] = []

    for sy in range(H):
        row = sy * W
        for sx in range(W):
            pos = row + sx
            if visited[pos] or alpha[pos] <= 8:
                continue
            q = deque([(sx, sy)])
            visited[pos] = 1
            pixels: list[tuple[int, int]] = []
            x0, y0, x1, y1 = sx, sy, sx, sy
            while q:
                cx, cy = q.popleft()
                pixels.append((cx, cy))
                if cx < x0: x0 = cx
                if cy < y0: y0 = cy
                if cx > x1: x1 = cx
                if cy > y1: y1 = cy
                for dy in range(-2, 3):
                    ny = cy + dy
                    if 0 <= ny < H:
                        nrow = ny * W
                        for dx in range(-2, 3):
                            nx = cx + dx
                            if 0 <= nx < W:
                                npos = nrow + nx
                                if not visited[npos] and alpha[npos] > 8:
                                    visited[npos] = 1
                                    q.append((nx, ny))
            if len(pixels) < min_pixels:
                continue
            comp = Image.new("RGBA", (x1 - x0 + 1, y1 - y0 + 1), (0, 0, 0, 0))
            dst_px = comp.load()
            for px, py in pixels:
                dst_px[px - x0, py - y0] = src_px[px, py]
            parts.append(comp)
    return parts


def build_fw3_water_hd_basic(basic_path: str, dst_path: str) -> Image.Image:
    """Build HD basic FW3 (Thuy Ngu) by smoothly upscaling the clean cutout and overlaying native HD Weapon3_0 & Helmet3_0_1_1."""
    scale = 4
    base_1x = Image.open(basic_path).convert("RGBA")
    W, H = base_1x.width * scale, base_1x.height * scale
    up = base_1x.resize((W, H), Image.LANCZOS)

    # Smooth stair-stepping then crisp up contours and alpha
    r, g, b, a = up.split()
    rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.GaussianBlur(0.8))
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2.2, percent=155, threshold=2))
    rgb = ImageEnhance.Contrast(rgb).enhance(1.05)
    rgb = ImageEnhance.Color(rgb).enhance(1.04)

    a_smooth = a.filter(ImageFilter.GaussianBlur(1.0)).point(
        lambda v: max(0, min(255, int((v - 128) * 1.9 + 128)))
    )
    r2, g2, b2 = rgb.split()
    base_clean = Image.merge("RGBA", (r2, g2, b2, a_smooth))
    # Erase old blurry leaf & orb green pixels peeking out around the helmet (above eyebrows y < 72)
    bpx = base_clean.load()
    for y in range(0, min(H, 72 * scale)):
        for x in range(158 * scale, W):
            pr, pg, pb, pa = bpx[x, y]
            if pa > 0 and pg > pb + 20 and pg > 85:
                bpx[x, y] = (0, 0, 0, 0)

    canvas = base_clean.copy()

    # 1. Native HD Weapon3_0 (blue crystal sword) aligned to crossguard gem & blade tip
    w3_src = os.path.join(SRC_ASSETS, "Images", "Equipment", "Weapons", "Weapon3_0.png")
    w3 = crop_tight(Image.open(w3_src).convert("RGBA"), pad=2)
    wpx = w3.load()
    w_gpts = [
        (x, y)
        for y in range(w3.height)
        for x in range(150, min(420, w3.width))
        if wpx[x, y][3] > 100 and wpx[x, y][1] > 210 and wpx[x, y][2] > 210 and wpx[x, y][0] < 160
    ]
    wgx = sum(p[0] for p in w_gpts) / len(w_gpts)
    wgy = sum(p[1] for p in w_gpts) / len(w_gpts)
    # Gem center aligned so top/bottom crossguard wings and blade fully cover 1x silhouette
    transform_and_paste(
        canvas,
        w3,
        wgx,
        wgy,
        dest_x=100.5 * scale,
        dest_y=131.5 * scale,
        rad=math.radians(-168.5),
        sx=0.70,
        sy=0.74,
    )

    # Restore mint pectoral fin & metallic shoulder cap in front of sword hilt (preserve clean alpha without dark edge)
    fin_mask = Image.new("L", (W, H), 0)
    mdr = ImageDraw.Draw(fin_mask)
    mdr.polygon(
        [
            (126 * scale, 102 * scale),
            (147 * scale, 99 * scale),
            (156 * scale, 120 * scale),
            (153 * scale, 136 * scale),
            (141 * scale, 137 * scale),
            (124 * scale, 127 * scale),
            (121 * scale, 115 * scale),
        ],
        fill=255,
    )
    fin_mask = fin_mask.filter(ImageFilter.GaussianBlur(2.5))
    fin_layer = base_clean.copy()
    fin_layer.putalpha(ImageChops.multiply(base_clean.getchannel("A"), fin_mask))
    canvas.alpha_composite(fin_layer)

    # 2. Native HD Helmet3_0_1_1 pieces (00=leaf, 01=orb, 02=dark cap, 03=left horn, 04=right horn)
    h3_src = os.path.join(SRC_ASSETS, "Images", "Equipment", "Helmet", "Helmet3_0_1_1.png")
    h3_parts = _slice_alpha_islands(h3_src, min_pixels=40)
    if len(h3_parts) >= 5:
        h_leaf, h_orb, h_cap, h_lhorn, h_rhorn = h3_parts[0], h3_parts[1], h3_parts[2], h3_parts[3], h3_parts[4]
        # Dark green cap behind leaf & horns
        transform_and_paste(
            canvas,
            h_cap,
            h_cap.width / 2.0,
            h_cap.height / 2.0,
            dest_x=174.5 * scale,
            dest_y=66.5 * scale,
            rad=math.radians(6.0),
            sx=0.70,
            sy=0.70,
        )
        # Bright green leaf
        transform_and_paste(
            canvas,
            h_leaf,
            h_leaf.width / 2.0,
            h_leaf.height / 2.0,
            dest_x=176.5 * scale,
            dest_y=52.0 * scale,
            rad=math.radians(-12.0),
            sx=0.85,
            sy=0.84,
        )
        # Right curved white horn (behind green orb)
        transform_and_paste(
            canvas,
            h_rhorn,
            h_rhorn.width / 2.0,
            h_rhorn.height / 2.0,
            dest_x=192.5 * scale,
            dest_y=59.0 * scale,
            rad=math.radians(-14.0),
            sx=0.60,
            sy=0.60,
        )
        # Left curved white horn (front left of cap, above left brow)
        transform_and_paste(
            canvas,
            h_lhorn,
            h_lhorn.width / 2.0,
            h_lhorn.height / 2.0,
            dest_x=169.0 * scale,
            dest_y=73.0 * scale,
            rad=math.radians(8.0),
            sx=0.56,
            sy=0.56,
        )
        # Green center orb (trim soft outer shadow slightly so it stays crisp)
        orb_px = h_orb.load()
        orb_clean = Image.new("RGBA", h_orb.size, (0, 0, 0, 0))
        oc_px = orb_clean.load()
        for oy in range(h_orb.height):
            for ox in range(h_orb.width):
                or_, og, ob, oa = orb_px[ox, oy]
                if oa > 45 and og > 40:
                    oc_px[ox, oy] = (or_, og, ob, oa)
        orb_clean = crop_tight(orb_clean, pad=1)
        transform_and_paste(
            canvas,
            orb_clean,
            orb_clean.width / 2.0,
            orb_clean.height / 2.0,
            dest_x=180.5 * scale,
            dest_y=60.5 * scale,
            rad=0.0,
            sx=0.92,
            sy=0.92,
        )

    out = crop_tight(canvas, pad=6)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    out.save(dst_path)
    return out


def assemble_helmet3_hd() -> Image.Image:
    """Assemble the 5 native HD pieces of Helmet3_0_1_1 into a single crisp starter helmet sprite."""
    h3_src = os.path.join(SRC_ASSETS, "Images", "Equipment", "Helmet", "Helmet3_0_1_1.png")
    h3_parts = _slice_alpha_islands(h3_src, min_pixels=40)
    canvas = Image.new("RGBA", (340, 340), (0, 0, 0, 0))
    if len(h3_parts) >= 5:
        h_leaf, h_orb, h_cap, h_lhorn, h_rhorn = h3_parts[0], h3_parts[1], h3_parts[2], h3_parts[3], h3_parts[4]
        ox, oy = 170.0, 175.0
        # Offsets relative to Helmet3_0_1_1 center matching build_fw3_water_hd_basic
        transform_and_paste(canvas, h_cap, h_cap.width / 2.0, h_cap.height / 2.0, ox - 8.0, oy + 24.0, math.radians(6.0), 0.70, 0.70)
        transform_and_paste(canvas, h_leaf, h_leaf.width / 2.0, h_leaf.height / 2.0, ox, oy - 34.0, math.radians(-12.0), 0.85, 0.84)
        transform_and_paste(canvas, h_rhorn, h_rhorn.width / 2.0, h_rhorn.height / 2.0, ox + 64.0, oy - 6.0, math.radians(-14.0), 0.60, 0.60)
        transform_and_paste(canvas, h_lhorn, h_lhorn.width / 2.0, h_lhorn.height / 2.0, ox - 30.0, oy + 50.0, math.radians(8.0), 0.56, 0.56)
        orb_px = h_orb.load()
        orb_clean = Image.new("RGBA", h_orb.size, (0, 0, 0, 0))
        oc_px = orb_clean.load()
        for oy_i in range(h_orb.height):
            for ox_i in range(h_orb.width):
                or_, og, ob, oa = orb_px[ox_i, oy_i]
                if oa > 45 and og > 40:
                    oc_px[ox_i, oy_i] = (or_, og, ob, oa)
        orb_clean = crop_tight(orb_clean, pad=1)
        transform_and_paste(canvas, orb_clean, orb_clean.width / 2.0, orb_clean.height / 2.0, ox + 16.0, oy, 0.0, 0.92, 0.92)
    return crop_tight(canvas, pad=2)


def draw_slot_normalized(
    canvas: Image.Image,
    img: Image.Image,
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    rot_deg: float = 0.0,
) -> None:
    """Place img centered at (cx*W, cy*H) fitted inside (box_w*W, box_h*H) and rotated clockwise by rot_deg."""
    W, H = canvas.size
    iw, ih = img.size
    if iw == 0 or ih == 0:
        return
    scale = min((box_w * W) / iw, (box_h * H) / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    scaled = img.resize((nw, nh), Image.LANCZOS)
    if abs(rot_deg) > 1e-3:
        # PIL rotate is CCW; negate rot_deg for clockwise rotation matching CSS/Canvas2D
        scaled = scaled.rotate(-rot_deg, resample=Image.BICUBIC, expand=True)
    px = int(round(cx * W - scaled.width / 2.0))
    py = int(round(cy * H - scaled.height / 2.0))
    canvas.alpha_composite(scaled, (px, py))


def export_glb_paperdoll(
    spec: dict,
    all_sprites: dict[tuple[str, int], list[SpriteInfo]],
    pd_dir: str,
    starter_dir: str,
    world_ppu: float = 4.0,
) -> dict:
    """Export clean bare body + hand layers onto one fixed-frame canvas and compute exact normalized anchors."""
    nodes = read_glb_nodes(spec["glb"])
    chars_idx = next(i for i, n in enumerate(nodes) if n.get("name") == "Characters" and n.get("children"))
    body_idx, body_mat = path_matrix(nodes, chars_idx, spec["body_path"])
    body_node = nodes[body_idx]
    body_tex = Image.open(os.path.join(SRC_ASSETS, spec["body_tex"])).convert("RGBA")
    body_lookup = build_sprite_lookup(all_sprites[spec["body_key"]])

    hide_exact = set(spec.get("hide", ()))
    hide_rx = [re.compile(p) for p in spec.get("hide_patterns", ())]
    front_set = set(spec.get("front", ()))
    used_counts: dict[str, int] = defaultdict(int)

    resolved_body = []
    for cid in body_node.get("children", []):
        cnode = nodes[cid]
        cname = cnode.get("name", "")
        if cname.startswith("bone_"):
            continue
        sp = resolve_sprite_for_node(cname, body_lookup, used_counts)
        if sp is None or should_hide(cname, hide_exact, hide_rx):
            continue
        m = mat_mul(body_mat, mat_local(cnode))
        resolved_body.append((cname, body_tex, sp, mat_decompose(m)))

    back_layers = [x for x in reversed(resolved_body) if x[0] not in front_set]
    hand_layers = [x for x in reversed(resolved_body) if x[0] in front_set]

    # Measure full warrior bounds cleanly using starter pose
    all_places = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
    for layer_list in (back_layers, hand_layers):
        for cname, tex_img, sp, (tx, ty, rad, sx, sy) in layer_list:
            part_img, piv_x, piv_y = crop_sprite(tex_img, sp)
            if part_img.width == 0 or part_img.height == 0:
                continue
            dx, dy = tx * world_ppu, -ty * world_ppu
            sc_x, sc_y = sx * world_ppu / sp.ppu, sy * world_ppu / sp.ppu
            diag = math.hypot(part_img.width * abs(sc_x), part_img.height * abs(sc_y)) + 16
            min_x, min_y = min(min_x, dx - diag), min(min_y, dy - diag)
            max_x, max_y = max(max_x, dx + diag), max(max_y, dy + diag)
            all_places.append((cname in front_set, part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y))

    eq_places = {}
    for slot, eq in spec["equip_map"].items():
        eq_tex = Image.open(os.path.join(SRC_ASSETS, eq["tex"])).convert("RGBA")
        eq_sp = next(sp for sp in all_sprites[eq["key"]] if sp.name == eq["sprite"])
        part_img, piv_x, piv_y = crop_sprite(eq_tex, eq_sp)
        tx, ty, rad, sx, sy = eq["pose"]
        dx, dy = tx * world_ppu, -ty * world_ppu
        sc_x, sc_y = sx * world_ppu / eq_sp.ppu, sy * world_ppu / eq_sp.ppu
        c, s = math.cos(rad), math.sin(rad)
        cx_loc = (part_img.width / 2.0 - piv_x) * sc_x
        cy_loc = (part_img.height / 2.0 - piv_y) * sc_y
        rcx = dx + cx_loc * c + cy_loc * s
        rcy = dy - cx_loc * s + cy_loc * c
        bw = part_img.width * abs(sc_x)
        bh = part_img.height * abs(sc_y)
        diag = math.hypot(bw, bh) + 16
        min_x, min_y = min(min_x, rcx - diag), min(min_y, rcy - diag)
        max_x, max_y = max(max_x, rcx + diag), max(max_y, rcy + diag)
        eq_places[slot] = (part_img, rcx, rcy, bw, bh, -math.degrees(rad))

    # Tight bounds of starter pose, then add uniform margin for larger Tier 2-5 gear
    tmp_w = max(64, int(math.ceil(max_x - min_x)) + 40)
    tmp_h = max(64, int(math.ceil(max_y - min_y)) + 40)
    tmp_ox, tmp_oy = -min_x + 20, -min_y + 20
    tmp_full = Image.new("RGBA", (tmp_w, tmp_h), (0, 0, 0, 0))
    for is_hand, part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y in all_places:
        if not is_hand:
            transform_and_paste(tmp_full, part_img, piv_x, piv_y, dx + tmp_ox, dy + tmp_oy, rad, sc_x, sc_y)
    for slot in ("plackart", "helmet", "weapon"):
        part_img, rcx, rcy, bw, bh, rot_cw = eq_places[slot]
        sc = part_img.resize((max(1, int(round(bw))), max(1, int(round(bh)))), Image.LANCZOS)
        if abs(rot_cw) > 1e-3:
            sc = sc.rotate(-rot_cw, resample=Image.BICUBIC, expand=True)
        tmp_full.alpha_composite(sc, (int(round(rcx + tmp_ox - sc.width / 2.0)), int(round(rcy + tmp_oy - sc.height / 2.0))))
    for is_hand, part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y in all_places:
        if is_hand:
            transform_and_paste(tmp_full, part_img, piv_x, piv_y, dx + tmp_ox, dy + tmp_oy, rad, sc_x, sc_y)

    tbox = tmp_full.getchannel("A").getbbox()
    mx, my = spec.get("margin", (170, 140))
    W = (tbox[2] - tbox[0]) + 2 * mx
    H = (tbox[3] - tbox[1]) + 2 * my
    ox = tmp_ox - tbox[0] + mx
    oy = tmp_oy - tbox[1] + my

    body_cv = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hand_cv = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for is_hand, part_img, piv_x, piv_y, dx, dy, rad, sc_x, sc_y in all_places:
        transform_and_paste(hand_cv if is_hand else body_cv, part_img, piv_x, piv_y, dx + ox, dy + oy, rad, sc_x, sc_y)

    body_fn = f"{spec['prefix']}_body.png"
    hand_fn = f"{spec['prefix']}_hand.png"
    body_cv.save(os.path.join(pd_dir, body_fn))
    hand_cv.save(os.path.join(pd_dir, hand_fn))

    starter_out = {}
    starter_cfg = {}
    for slot, (part_img, rcx, rcy, bw, bh, rot_cw) in eq_places.items():
        # Account for tight crop on starter piece (already cropped via crop_sprite, keep exact)
        s_fn = f"FW{spec['fwId']}_{slot}.png"
        part_img.save(os.path.join(starter_dir, s_fn))
        starter_out[slot] = f"ngu-chien/paperdoll/starter/{s_fn}"
        starter_cfg[slot] = {
            "cx": round((rcx + ox) / W, 4),
            "cy": round((rcy + oy) / H, 4),
            "boxW": round(bw / W, 4),
            "boxH": round(bh / H, 4),
            "rotDeg": round(rot_cw, 2),
        }

    return {
        "fwId": spec["fwId"],
        "canvas": [W, H],
        "body": f"ngu-chien/paperdoll/{body_fn}",
        "hand": f"ngu-chien/paperdoll/{hand_fn}",
        "starter": starter_out,
        "starterAnchors": starter_cfg,
    }


def export_fw3_paperdoll(basic_path: str, pd_dir: str, starter_dir: str) -> dict:
    """Export FW3 (Thuy Ngu) clean bare body + hand layers + starter/tier anchors."""
    scale = 4
    base_1x = Image.open(basic_path).convert("RGBA")
    uw, uh = base_1x.width * scale, base_1x.height * scale
    up = base_1x.resize((uw, uh), Image.LANCZOS)
    r, g, b, a = up.split()
    rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.GaussianBlur(0.8))
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2.2, percent=155, threshold=2))
    rgb = ImageEnhance.Contrast(rgb).enhance(1.05)
    rgb = ImageEnhance.Color(rgb).enhance(1.04)
    a_smooth = a.filter(ImageFilter.GaussianBlur(1.0)).point(lambda v: max(0, min(255, int((v - 128) * 1.9 + 128))))
    r2, g2, b2 = rgb.split()
    clean = Image.merge("RGBA", (r2, g2, b2, a_smooth))

    mx, my = 180, 150
    W, H = uw + 2 * mx, uh + 2 * my
    body_cv = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    body_cv.paste(clean, (mx, my))

    # Isolate mint pectoral fin + shoulder cap into hand layer
    fin_mask = Image.new("L", (W, H), 0)
    mdr = ImageDraw.Draw(fin_mask)
    mdr.polygon(
        [
            (mx + 126 * scale, my + 102 * scale),
            (mx + 147 * scale, my + 99 * scale),
            (mx + 156 * scale, my + 120 * scale),
            (mx + 153 * scale, my + 136 * scale),
            (mx + 141 * scale, my + 137 * scale),
            (mx + 124 * scale, my + 127 * scale),
            (mx + 121 * scale, my + 115 * scale),
        ],
        fill=255,
    )
    fin_mask = fin_mask.filter(ImageFilter.GaussianBlur(2.5))
    hand_cv = body_cv.copy()
    hand_cv.putalpha(ImageChops.multiply(body_cv.getchannel("A"), fin_mask))

    # Remove old blurry helmet (leaf + cap + white horns) & old sword cleanly (preserving icy-cyan fins & purple torso)
    bpx = body_cv.load()
    for y in range(my, my + 82 * scale):
        for x in range(mx + 152 * scale, min(W, mx + 210 * scale)):
            pr, pg, pb, pa = bpx[x, y]
            if pa == 0:
                continue
            # Above y=69*scale on crown/forehead (x >= 161*scale): erase entire old starter helmet & horns
            if x >= mx + 161 * scale and y < my + 69 * scale:
                bpx[x, y] = (0, 0, 0, 0)
                continue
            is_cap_green = (pg > pr + 12 and pg > pb + 12 and max(pr, pb) < 95)
            is_white_horn = (y < my + 74 * scale and x >= mx + 160 * scale and pr > 180 and pg > 195 and pb > 155)
            if is_cap_green or is_white_horn:
                bpx[x, y] = (0, 0, 0, 0)
    for y in range(my + 104 * scale, min(H, my + uh)):
        for x in range(mx, mx + 128 * scale):
            pr, pg, pb, pa = bpx[x, y]
            if pa == 0:
                continue
            # Ventral icy-cyan fins are bright cyan (G ~ B >= 165); old sword blade is indigo (G << B) or grey
            is_bright_cyan_fin = (pb > 175 and pg > 165 and pg >= pb - 30 and pr < 125)
            is_torso = (x >= mx + 86 * scale and y <= my + 145 * scale and pb > 105 and pg < 95)
            if not is_bright_cyan_fin and not is_torso:
                bpx[x, y] = (0, 0, 0, 0)

    body_cv.save(os.path.join(pd_dir, "FW3_water_body.png"))
    hand_cv.save(os.path.join(pd_dir, "FW3_water_hand.png"))

    h3_im = assemble_helmet3_hd()
    h3_im.save(os.path.join(starter_dir, "FW3_helmet.png"))

    w3_src = os.path.join(SRC_ASSETS, "Images", "Equipment", "Weapons", "Weapon3_0.png")
    w3_im = crop_tight(Image.open(w3_src).convert("RGBA"), pad=2)
    w3_im.save(os.path.join(starter_dir, "FW3_weapon.png"))
    wpx = w3_im.load()
    w_gpts = [
        (x, y)
        for y in range(w3_im.height)
        for x in range(150, min(420, w3_im.width))
        if wpx[x, y][3] > 100 and wpx[x, y][1] > 210 and wpx[x, y][2] > 210 and wpx[x, y][0] < 160
    ]
    wgx = sum(p[0] for p in w_gpts) / len(w_gpts)
    wgy = sum(p[1] for p in w_gpts) / len(w_gpts)
    rad = math.radians(-168.5)
    sx, sy = 0.70, 0.74
    c, s = math.cos(rad), math.sin(rad)
    cx_loc = (w3_im.width / 2.0 - wgx) * sx
    cy_loc = (w3_im.height / 2.0 - wgy) * sy
    wcx = mx + 100.5 * scale + cx_loc * c + cy_loc * s
    wcy = my + 131.5 * scale - cx_loc * s + cy_loc * c

    return {
        "fwId": 3,
        "canvas": [W, H],
        "body": "ngu-chien/paperdoll/FW3_water_body.png",
        "hand": "ngu-chien/paperdoll/FW3_water_hand.png",
        "starter": {
            "helmet": "ngu-chien/paperdoll/starter/FW3_helmet.png",
            "plackart": None,
            "weapon": "ngu-chien/paperdoll/starter/FW3_weapon.png",
        },
        "starterAnchors": {
            "helmet": {
                "cx": round((mx + 175.0 * scale) / W, 4),
                "cy": round((my + 58.0 * scale) / H, 4),
                "boxW": round(h3_im.width / W, 4),
                "boxH": round(h3_im.height / H, 4),
                "rotDeg": 0.0,
            },
            "plackart": None,
            "weapon": {
                "cx": round(wcx / W, 4),
                "cy": round(wcy / H, 4),
                "boxW": round((w3_im.width * sx) / W, 4),
                "boxH": round((w3_im.height * sy) / H, 4),
                "rotDeg": round(168.5, 2),
            },
        },
    }


def export_fw4_paperdoll(hd_path: str, pd_dir: str, starter_dir: str) -> dict:
    """Export FW4 (Hoa Ngu) clean body (starter spear removed) + hand fin + starter weapon anchors."""
    base = Image.open(hd_path).convert("RGBA")
    mx_l, my_t, mx_r, my_b = 200, 130, 150, 110
    W = base.width + mx_l + mx_r
    H = base.height + my_t + my_b
    body_cv = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    body_cv.paste(base, (mx_l, my_t))

    # Isolate orange pectoral fin + gold shoulder clasp holding weapon shaft
    fin_mask = Image.new("L", (W, H), 0)
    mdr = ImageDraw.Draw(fin_mask)
    mdr.polygon(
        [
            (mx_l + 324, my_t + 435),
            (mx_l + 382, my_t + 448),
            (mx_l + 422, my_t + 510),
            (mx_l + 408, my_t + 575),
            (mx_l + 345, my_t + 585),
            (mx_l + 310, my_t + 545),
            (mx_l + 305, my_t + 490),
        ],
        fill=255,
    )
    fin_mask = fin_mask.filter(ImageFilter.GaussianBlur(2.5))
    hand_cv = body_cv.copy()
    hand_cv.putalpha(ImageChops.multiply(body_cv.getchannel("A"), fin_mask))

    # Erase starter spear (upper blade + outline + shaft + bottom butt) cleanly while preserving orange body & blue steam
    bpx = body_cv.load()
    for y in range(my_t, min(H, my_t + 665)):
        for x in range(mx_l + 45, min(W, mx_l + 435)):
            pr, pg, pb, pa = bpx[x, y]
            if pa == 0:
                continue
            rx, ry = x - mx_l, y - my_t
            is_steam = (pb > pr + 14 and pb > 135)
            is_orange = (pr > 160 and pr - pb > 65)
            if is_steam or is_orange:
                continue
            # Full blade + dark outline top-left
            if rx < 275 and ry < 415:
                bpx[x, y] = (0, 0, 0, 0)
            # Diagonal brown shaft between blade (220,260) and fin (345,500) + bottom butt
            elif 175 <= rx <= 345 and 235 <= ry <= 515 and abs((rx - 220) * 1.45 - (ry - 260)) < 48:
                bpx[x, y] = (0, 0, 0, 0)
            elif 365 <= rx <= 435 and 570 <= ry <= 660 and ry - 575 < (rx - 365) * 1.4 + 32 and pb < 95:
                bpx[x, y] = (0, 0, 0, 0)

    body_cv.save(os.path.join(pd_dir, "FW4_fire_body.png"))
    hand_cv.save(os.path.join(pd_dir, "FW4_fire_hand.png"))

    w4_src = os.path.join(SRC_ASSETS, "Images", "Equipment", "Weapons", "Weapon4_0.png")
    w4_im = crop_tight(Image.open(w4_src).convert("RGBA"), pad=2)
    w4_im.save(os.path.join(starter_dir, "FW4_weapon.png"))

    return {
        "fwId": 4,
        "canvas": [W, H],
        "body": "ngu-chien/paperdoll/FW4_fire_body.png",
        "hand": "ngu-chien/paperdoll/FW4_fire_hand.png",
        "starter": {
            "helmet": None,
            "plackart": None,
            "weapon": "ngu-chien/paperdoll/starter/FW4_weapon.png",
        },
        "starterAnchors": {
            "helmet": None,
            "plackart": None,
            "weapon": {
                "cx": round((mx_l + 245.0) / W, 4),
                "cy": round((my_t + 315.0) / H, 4),
                "boxW": 0.62,
                "boxH": 0.115,
                "rotDeg": -129.0,
            },
        },
    }


def compose_paperdoll_warrior(
    pd_info: dict,
    slots_cfg: dict,
    equip_images: dict[str, Image.Image | None],
    is_starter: bool = False,
) -> Image.Image:
    """Compose a Ngư Chiến from paperdoll body + hand + optional equipment sprites."""
    canvas = Image.open(os.path.join(OUT_DIR, pd_info["body"])).convert("RGBA")
    hand_im = Image.open(os.path.join(OUT_DIR, pd_info["hand"])).convert("RGBA")
    over_hand = bool(slots_cfg.get("weaponOverHand", False))

    def draw_s(slot: str) -> None:
        im = equip_images.get(slot)
        if im is None:
            return
        anc = pd_info["starterAnchors"].get(slot) if is_starter else slots_cfg.get(slot)
        if anc is None:
            anc = slots_cfg.get(slot)
        if anc is None:
            return
        draw_slot_normalized(canvas, im, anc["cx"], anc["cy"], anc["boxW"], anc["boxH"], anc["rotDeg"])

    draw_s("plackart")
    draw_s("helmet")
    if over_hand:
        canvas.alpha_composite(hand_im)
        draw_s("weapon")
    else:
        draw_s("weapon")
        canvas.alpha_composite(hand_im)
    return crop_tight(canvas, pad=6)


def extract_chroma_magenta(src_path: str, dst_path: str) -> Image.Image:
    """Remove flat #FF00FF magenta backdrop (including enclosed pockets) + edge despill."""
    im = Image.open(src_path).convert("RGBA")
    W, H = im.size
    px = im.load()

    def mag_strength(r: int, g: int, b: int) -> float:
        # High when R and B are bright and G is low
        return min(r, b) - g

    # Seed from image borders AND strong internal magenta pockets (e.g. enclosed by spear/steam)
    bg_mask = bytearray(W * H)
    q: deque[tuple[int, int]] = deque()
    for y in range(H):
        for x in range(W):
            r, g, b, _ = px[x, y]
            ms = mag_strength(r, g, b)
            if ms > 115 or ((x in (0, W - 1) or y in (0, H - 1)) and ms > 55):
                bg_mask[y * W + x] = 1
                q.append((x, y))

    while q:
        cx, cy = q.popleft()
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < W and 0 <= ny < H:
                npos = ny * W + nx
                if not bg_mask[npos]:
                    r, g, b, _ = px[nx, ny]
                    if mag_strength(r, g, b) > 55:
                        bg_mask[npos] = 1
                        q.append((nx, ny))

    # Keep only largest foreground island
    visited = bytearray(W * H)
    best_comp: list[tuple[int, int]] = []
    for sy in range(H):
        for sx in range(W):
            pos = sy * W + sx
            if bg_mask[pos] or visited[pos]:
                continue
            comp: list[tuple[int, int]] = []
            cq: deque[tuple[int, int]] = deque([(sx, sy)])
            visited[pos] = 1
            while cq:
                cx, cy = cq.popleft()
                comp.append((cx, cy))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        npos = ny * W + nx
                        if not bg_mask[npos] and not visited[npos]:
                            visited[npos] = 1
                            cq.append((nx, ny))
            if len(comp) > len(best_comp):
                best_comp = comp

    fg_set = bytearray(W * H)
    for x, y in best_comp:
        fg_set[y * W + x] = 1

    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    opx = out.load()
    for x, y in best_comp:
        r, g, b, _ = px[x, y]
        # Despill any magenta-contaminated fringe pixels near transparent borders
        touch_bg = any(
            not (0 <= x + dx < W and 0 <= y + dy < H) or not fg_set[(y + dy) * W + (x + dx)]
            for dx in range(-2, 3) for dy in range(-2, 3)
        )
        ms = mag_strength(r, g, b)
        if touch_bg and ms > 15:
            # Clamp R & B down toward G to neutralize pink halo + fade alpha smoothly
            cap = g + 18
            nr, nb = min(r, cap), min(b, cap)
            a = int(max(0, min(255, 255 - (ms - 15) * 4.5)))
            opx[x, y] = (nr, g, nb, a)
        else:
            opx[x, y] = (r, g, b, 255)

    cropped = crop_tight(out, pad=6)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    cropped.save(dst_path)
    return cropped


def assemble_rig(
    tex_rel: str,
    sprite_key: tuple[str, int],
    glb_rel: str,
    rig_name: str,
    all_sprites: dict[tuple[str, int], list[SpriteInfo]],
    *,
    require_parts: Iterable[str] = (),
    hide_parts: Iterable[str] = (),
    hide_patterns: Iterable[str] = (),
    order_override: Callable[[list[tuple[str, SpriteInfo, tuple[float, float, float, float, float]]]], list] | None = None,
    export_parts_dir: str | None = None,
    flip_x: bool = False,
    pad: int = 8,
) -> Image.Image:
    """Assemble a 2D PSB character rig from Texture2D + Sprite JSONs + GLB hierarchy."""
    tex_path = os.path.join(SRC_ASSETS, tex_rel)
    tex_img = Image.open(tex_path).convert("RGBA")
    sprites = all_sprites[sprite_key]
    lookup = build_sprite_lookup(sprites)
    nodes = read_glb_nodes(glb_rel)
    rig = find_rig_node(nodes, rig_name, require_parts=require_parts)

    hide_exact = set(hide_parts)
    hide_rx = [re.compile(p) for p in hide_patterns]
    used_counts: dict[str, int] = defaultdict(int)

    # First pass in original front-to-back order to resolve duplicate names consistently
    resolved = []
    for cid in rig["children"]:
        cnode = nodes[cid]
        cname = cnode.get("name", "")
        if cname.startswith("bone_"):
            continue
        sp = resolve_sprite_for_node(cname, lookup, used_counts)
        if sp is None:
            continue
        if should_hide(cname, hide_exact, hide_rx):
            continue
        resolved.append((cname, sp, node_transform_unity(cnode)))

    if export_parts_dir:
        os.makedirs(export_parts_dir, exist_ok=True)
        for idx, (cname, sp, _) in enumerate(resolved):
            part_img, _, _ = crop_sprite(tex_img, sp)
            safe = re.sub(r"[^\w\-]+", "_", cname)
            part_img.save(os.path.join(export_parts_dir, f"{idx:02d}_{safe}.png"))

    # PSB children in GLB are front-to-back -> reverse to draw back-to-front
    draw_list = list(reversed(resolved))
    if order_override is not None:
        draw_list = order_override(draw_list)

    # Compute generous canvas bounds in Y-down pixel coordinates
    placements = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
    for cname, sp, (tx, ty, rad, sx, sy) in draw_list:
        part_img, piv_x, piv_y = crop_sprite(tex_img, sp)
        if part_img.width == 0 or part_img.height == 0:
            continue
        dx = tx * sp.ppu
        dy = -ty * sp.ppu
        diag = math.hypot(part_img.width * abs(sx), part_img.height * abs(sy)) + 20
        min_x = min(min_x, dx - diag)
        min_y = min(min_y, dy - diag)
        max_x = max(max_x, dx + diag)
        max_y = max(max_y, dy + diag)
        placements.append((part_img, piv_x, piv_y, dx, dy, rad, sx, sy))

    if not placements:
        raise RuntimeError(f"No drawable parts for {rig_name} in {glb_rel}")

    W = max(64, int(math.ceil(max_x - min_x)) + 40)
    H = max(64, int(math.ceil(max_y - min_y)) + 40)
    ox = -min_x + 20
    oy = -min_y + 20

    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for part_img, piv_x, piv_y, dx, dy, rad, sx, sy in placements:
        transform_and_paste(canvas, part_img, piv_x, piv_y, dx + ox, dy + oy, rad, sx, sy)

    out = crop_tight(canvas, pad=pad)
    if flip_x:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out


def assemble_fairy_wing(
    upper_name: str,
    lower_name: str,
    glb_rel: str,
    upper_piv: tuple[float, float] = (0.93141943, 0.1570973),
    upper_ppu: float = 256.0,
    lower_piv: tuple[float, float] = (0.9051037, 0.692185),
    lower_ppu: float = 350.0,
) -> Image.Image:
    """Assemble Wing_3_5_1..5 from NearUpper/NearLower textures and GLB Far/Near transforms."""
    upper_img = Image.open(os.path.join(TEX_DIR, upper_name)).convert("RGBA")
    lower_img = Image.open(os.path.join(TEX_DIR, lower_name)).convert("RGBA")
    nodes = read_glb_nodes(glb_rel)

    far = next(n for n in nodes if n.get("name") == "Far")
    near = next(n for n in nodes if n.get("name") == "Near")

    # Unity pivot is bottom-up; convert to top-down pixel coordinates
    up_px = upper_img.width * upper_piv[0]
    up_py = upper_img.height * (1.0 - upper_piv[1])
    lo_px = lower_img.width * lower_piv[0]
    lo_py = lower_img.height * (1.0 - lower_piv[1])

    # Render with dynamic bounds at world PPU = 10 so wing tips are never clipped
    world_ppu = 10.0
    parts = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
    for wing_node in (far, near):
        tx, ty, rad, sx, sy = node_transform_unity(wing_node)
        dx = tx * world_ppu
        dy = -ty * world_ppu
        for img, px, py, ppu in ((lower_img, lo_px, lo_py, lower_ppu), (upper_img, up_px, up_py, upper_ppu)):
            sc_x = sx * world_ppu / ppu
            sc_y = sy * world_ppu / ppu
            diag = math.hypot(img.width * abs(sc_x), img.height * abs(sc_y)) + 40
            min_x = min(min_x, dx - diag)
            min_y = min(min_y, dy - diag)
            max_x = max(max_x, dx + diag)
            max_y = max(max_y, dy + diag)
            parts.append((img, px, py, dx, dy, rad, sc_x, sc_y))

    W = max(64, int(math.ceil(max_x - min_x)) + 40)
    H = max(64, int(math.ceil(max_y - min_y)) + 40)
    ox = -min_x + 20
    oy = -min_y + 20
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for img, px, py, dx, dy, rad, sc_x, sc_y in parts:
        transform_and_paste(canvas, img, px, py, dx + ox, dy + oy, rad=rad, sx=sc_x, sy=sc_y)

    return crop_tight(canvas, pad=10)


def extract_connected_parts(src_path: str, out_dir: str, prefix: str = "part") -> list[str]:
    """Slice isolated transparent islands from a texture atlas lacking GLB hierarchy."""
    os.makedirs(out_dir, exist_ok=True)
    im = Image.open(src_path).convert("RGBA")
    W, H = im.size
    alpha = im.getchannel("A").tobytes()
    visited = bytearray(W * H)
    saved = []
    idx = 0

    for sy in range(H):
        row = sy * W
        for sx in range(W):
            pos = row + sx
            if visited[pos] or alpha[pos] <= 8:
                continue
            # BFS over 8-neighborhood within 2px gap tolerance so soft glow halos stay attached
            q = deque([(sx, sy)])
            visited[pos] = 1
            pixels: list[tuple[int, int]] = []
            x0, y0, x1, y1 = sx, sy, sx, sy
            while q:
                cx, cy = q.popleft()
                pixels.append((cx, cy))
                if cx < x0: x0 = cx
                if cy < y0: y0 = cy
                if cx > x1: x1 = cx
                if cy > y1: y1 = cy
                for dy in range(-2, 3):
                    ny = cy + dy
                    if 0 <= ny < H:
                        nrow = ny * W
                        for dx in range(-2, 3):
                            nx = cx + dx
                            if 0 <= nx < W:
                                npos = nrow + nx
                                if not visited[npos] and alpha[npos] > 8:
                                    visited[npos] = 1
                                    q.append((nx, ny))
            if len(pixels) < 40:
                continue
            cw, ch = x1 - x0 + 1, y1 - y0 + 1
            comp = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            src_px = im.load()
            dst_px = comp.load()
            for px, py in pixels:
                dst_px[px - x0, py - y0] = src_px[px, py]
            out_name = f"{prefix}_{idx:02d}.png"
            comp.save(os.path.join(out_dir, out_name))
            saved.append(out_name)
            idx += 1
    return saved


def make_contact_sheet(
    items: list[tuple[str, str]],
    out_path: str,
    title: str,
    cols: int = 5,
    cell: int = 220,
) -> None:
    """Build a dark-themed visual preview contact sheet for QA inspection."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = max(1, (len(items) + cols - 1) // cols)
    th = 30
    lh = 22
    w = cols * cell
    h = th + rows * (cell + lh)
    sheet = Image.new("RGBA", (w, h), (22, 28, 42, 255))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle([0, 0, w, th], fill=(12, 18, 28, 255))
    dr.text((10, 8), f"{title} ({len(items)} items)", fill=(255, 224, 130), font=FONT)

    for i, (label, path) in enumerate(items):
        r, c = divmod(i, cols)
        x0 = c * cell
        y0 = th + r * (cell + lh)
        dr.rectangle([x0 + 3, y0 + 3, x0 + cell - 4, y0 + cell + lh - 4], outline=(48, 65, 92, 255))
        with Image.open(path) as im:
            im_rgba = im.convert("RGBA")
            im_rgba.thumbnail((cell - 16, cell - 16), Image.LANCZOS)
            px = x0 + (cell - im_rgba.width) // 2
            py = y0 + (cell - im_rgba.height) // 2
            sheet.alpha_composite(im_rgba, (px, py))
        dr.text((x0 + 8, y0 + cell + 2), label[:30], fill=(220, 235, 250), font=FONT_SM)

    sheet.save(out_path)


def copy_clean(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def save_tight(src: str, dst: str, pad: int = 6) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        crop_tight(im.convert("RGBA"), pad=pad).save(dst)


def extract_basic_warrior_cutout(src_path: str, dst_path: str, mode: str) -> Image.Image:
    """Extract a clean transparent warrior cutout from a cyan-backdrop reference card."""
    im = Image.open(src_path).convert("RGBA")
    W, H = im.size
    px = im.load()
    bg_r, bg_g, bg_b = 66, 167, 207

    # 1. Pre-mask banner / caption text regions before flood-filling the cyan backdrop
    forced_bg = bytearray(W * H)
    for y in range(H):
        row = y * W
        for x in range(W):
            r, g, b, _ = px[x, y]
            if mode == "hoa" and y <= 21:
                # Top tan banner + 1px border + dark title text; keep only the spear tip in x=[52..74]
                is_tan = abs(r - 200) + abs(g - 184) + abs(b - 166) < 70
                is_dark = max(r, g, b) < 95
                if x < 52 or x > 74 or is_tan or is_dark:
                    forced_bg[row + x] = 1
            elif mode == "thuy" and y >= 165:
                # Bottom orange/brown caption text; preserve cool cyan/blue ventral fins (b > r + 10)
                if r >= b - 4 or max(r, g, b) < 90:
                    forced_bg[row + x] = 1

    def is_bg_color(r: int, g: int, b: int) -> bool:
        return math.sqrt((r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2) <= 36.0

    # 2. Flood-fill from image borders (and any forced_bg seeds) over cyan background
    bg_mask = bytearray(forced_bg)
    q: deque[tuple[int, int]] = deque()
    for y in range(H):
        for x in range(W):
            pos = y * W + x
            if forced_bg[pos]:
                q.append((x, y))
            elif x in (0, W - 1) or y in (0, H - 1):
                r, g, b, _ = px[x, y]
                if is_bg_color(r, g, b):
                    bg_mask[pos] = 1
                    q.append((x, y))

    while q:
        cx, cy = q.popleft()
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < W and 0 <= ny < H:
                npos = ny * W + nx
                if not bg_mask[npos]:
                    r, g, b, _ = px[nx, ny]
                    if is_bg_color(r, g, b):
                        bg_mask[npos] = 1
                        q.append((nx, ny))

    # 3. Keep only the largest foreground connected component (drops stray text specks)
    visited = bytearray(W * H)
    best_comp: list[tuple[int, int]] = []
    for sy in range(H):
        for sx in range(W):
            pos = sy * W + sx
            if bg_mask[pos] or visited[pos]:
                continue
            comp: list[tuple[int, int]] = []
            cq: deque[tuple[int, int]] = deque([(sx, sy)])
            visited[pos] = 1
            while cq:
                cx, cy = cq.popleft()
                comp.append((cx, cy))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        npos = ny * W + nx
                        if not bg_mask[npos] and not visited[npos]:
                            visited[npos] = 1
                            cq.append((nx, ny))
            if len(comp) > len(best_comp):
                best_comp = comp

    fg_set = bytearray(W * H)
    for x, y in best_comp:
        fg_set[y * W + x] = 1

    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    opx = out.load()
    for x, y in best_comp:
        r, g, b, _ = px[x, y]
        # Feather 1px boundary touching removed background to avoid jagged cyan halo
        touch_bg = any(
            not (0 <= x + dx < W and 0 <= y + dy < H) or not fg_set[(y + dy) * W + (x + dx)]
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )
        if touch_bg:
            dist = math.sqrt((r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2)
            a = int(max(30, min(255, (dist - 20.0) * 5.5)))
            opx[x, y] = (r, g, b, a)
        else:
            opx[x, y] = (r, g, b, 255)

    cropped = crop_tight(out, pad=4)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    cropped.save(dst_path)
    return cropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and assemble my-fish game assets")
    parser.add_argument("--export-parts", action="store_true", help="Also slice each rig into individual part PNGs")
    args = parser.parse_args()

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR, ignore_errors=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    all_sprites = load_all_sprites()
    manifest: dict = {
        "source": "Game assets/Assets",
        "ca_giong": {"assembled": [], "cards": [], "parts": [], "breed_ingredients": [], "pet_icons": []},
        "ngu_chien": {"full": [], "assembled": [], "skins": [], "elements": []},
        "trang_bi": {"icons": {}, "wearable": {"helmet": [], "plackart": [], "weapon": [], "wings": []}},
        "boss_quai": [],
    }

    def pdir(name: str) -> str | None:
        return os.path.join(OUT_DIR, "_parts", name) if args.export_parts else None

    # ------------------------------------------------------------------ 1. CA GIONG
    ca_ass_dir = os.path.join(OUT_DIR, "ca-giong", "assembled")
    os.makedirs(ca_ass_dir, exist_ok=True)

    # Fish1 (Ca Moi / Sardine)
    im = assemble_rig(
        "Texture2D/Fish1.png",
        ("sharedassets3.assets", 5),
        r"SceneHierarchyObject\Aquarium0.glb",
        "Fish",
        all_sprites,
        require_parts=("FrontEye", "BackEye", "PectoralFin", "Body"),
        export_parts_dir=pdir("Fish1"),
    )
    out = os.path.join(ca_ass_dir, "Fish1_sardine.png")
    im.save(out)
    manifest["ca_giong"]["assembled"].append({"name": "Fish1_sardine", "path": "ca-giong/assembled/Fish1_sardine.png", "size": list(im.size)})

    # Fish11 (Ca Thien Than soc den trang / Angelfish)
    im = assemble_rig(
        "Texture2D/Fish11.png",
        ("sharedassets0.assets", 29),
        r"PrefabHierarchyObject\Fish11.glb",
        "Fish11",
        all_sprites,
        require_parts=("Body", "Caudal Fin"),
        hide_parts=("Eye Close",),
        export_parts_dir=pdir("Fish11"),
    )
    out = os.path.join(ca_ass_dir, "Fish11_angelfish.png")
    im.save(out)
    manifest["ca_giong"]["assembled"].append({"name": "Fish11_angelfish", "path": "ca-giong/assembled/Fish11_angelfish.png", "size": list(im.size)})

    # Fish53 (Ca Map Hai Tac - atlas without GLB rig; export sliced components)
    f53_parts = extract_connected_parts(
        os.path.join(TEX_DIR, "Fish53.png"),
        os.path.join(ca_ass_dir, "Fish53_pirate_shark_parts"),
        prefix="fish53",
    )
    manifest["ca_giong"]["assembled"].append({
        "name": "Fish53_pirate_shark_parts",
        "path": "ca-giong/assembled/Fish53_pirate_shark_parts",
        "note": "Atlas without GLB rig; sliced into components. Pre-assembled version is in ca-giong/cards/fish_pirate_shark.png.",
        "partsCount": len(f53_parts),
    })

    # Pre-assembled fish cards (12 species)
    cards_src = os.path.join(RES_DIR, "memoryfish", "cards")
    cards_dst = os.path.join(OUT_DIR, "ca-giong", "cards")
    for fn in sorted(os.listdir(cards_src)):
        if fn.startswith("fish_") and fn.endswith(".png"):
            dst = os.path.join(cards_dst, fn)
            save_tight(os.path.join(cards_src, fn), dst, pad=4)
            manifest["ca_giong"]["cards"].append(f"ca-giong/cards/{fn}")

    # Fish parts (F_Bone_1..5, F_CaudalFin_1..5, F_Element_1..5, F_Eye_1..5, F_PectoralFin_1..5)
    for fn in sorted(os.listdir(os.path.join(RES_DIR, "items"))):
        if fn.endswith(".png"):
            copy_clean(os.path.join(RES_DIR, "items", fn), os.path.join(OUT_DIR, "ca-giong", "parts", fn))
            manifest["ca_giong"]["parts"].append(f"ca-giong/parts/{fn}")
    for fn in sorted(os.listdir(os.path.join(RES_DIR, "breedingredient"))):
        if fn.endswith(".png"):
            copy_clean(os.path.join(RES_DIR, "breedingredient", fn), os.path.join(OUT_DIR, "ca-giong", "breed-ingredients", fn))
            manifest["ca_giong"]["breed_ingredients"].append(f"ca-giong/breed-ingredients/{fn}")
    for fn in sorted(os.listdir(os.path.join(RES_DIR, "icons", "pet"))):
        if fn.endswith(".png"):
            copy_clean(os.path.join(RES_DIR, "icons", "pet", fn), os.path.join(OUT_DIR, "ca-giong", "pet-icons", fn))
            manifest["ca_giong"]["pet_icons"].append(f"ca-giong/pet-icons/{fn}")

    # ------------------------------------------------------------------ 2. NGU CHIEN (FULL + BASE + SKINS)
    fw_full_map = {
        "warrior_metal.png": "FW1_metal.png",
        "warrior_wood.png": "FW2_wood.png",
        "warrior_water.png": "FW3_water.png",
        "warrior_fire.png": "FW4_fire.png",
        "warrior_earth.png": "FW5_earth.png",
    }
    for src_fn, dst_fn in fw_full_map.items():
        src = os.path.join(cards_src, src_fn)
        if os.path.exists(src):
            save_tight(src, os.path.join(OUT_DIR, "ngu-chien", "full", dst_fn), pad=4)
            manifest["ngu_chien"]["full"].append(f"ngu-chien/full/{dst_fn}")

    elem_names = {1: "Kim_Metal", 2: "Moc_Wood", 3: "Thuy_Water", 4: "Hoa_Fire", 5: "Tho_Earth"}
    for eid, ename in elem_names.items():
        copy_clean(
            os.path.join(RES_DIR, "icons", "fishwarriorelement", f"E{eid}.png"),
            os.path.join(OUT_DIR, "ngu-chien", "elements", f"E{eid}_{ename}.png"),
        )
        manifest["ngu_chien"]["elements"].append(f"ngu-chien/elements/E{eid}_{ename}.png")

    fw_rigs = [
        {
            "out": "FW1_metal_classic_equipped.png",
            "tex": "Texture2D/FishWarrior1_1.png",
            "key": ("resources.assets", 237),
            "glb": r"PrefabHierarchyObject\FishWarrior1_BK.glb",
            "node": "FishWarrior",
            "hide": ("CloseEye",),
        },
        {
            "out": "FW1_metal_classic_bare.png",
            "tex": "Texture2D/FishWarrior1_1.png",
            "key": ("resources.assets", 237),
            "glb": r"PrefabHierarchyObject\FishWarrior1_BK.glb",
            "node": "FishWarrior",
            "hide": ("CloseEye", "Helmet", "Plackart", "Weapon"),
        },
        {
            "out": "FW2_wood_classic_equipped.png",
            "tex": "Texture2D/FishWarrior2.png",
            "key": ("resources.assets", 235),
            "glb": r"PrefabHierarchyObject\FishWarrior2.glb",
            "node": "FishWarrior2",
            "hide": ("CloseEye", "CloseEye_1"),
        },
        {
            "out": "FW2_wood_classic_bare.png",
            "tex": "Texture2D/FishWarrior2.png",
            "key": ("resources.assets", 235),
            "glb": r"PrefabHierarchyObject\FishWarrior2.glb",
            "node": "FishWarrior2",
            "hide": ("CloseEye", "CloseEye_1", "Helmet", "Plackart", "Weapon"),
        },
        {
            "out": "FW2_wood_hd.png",
            "tex": "Texture2D/F2.png",
            "key": ("resources.assets", 222),
            "glb": r"PrefabHierarchyObject\FishWarrior2_0.glb",
            "node": "F2",
            # Keep open eyes (E1_0, E2_0) & primary mouth/body (M1, B); hide blink/alt frames
            "hide": ("B_2", "M1_2", "E1_1", "E1_2", "E1_3", "E1_1_1", "E1_2_1", "E1_3_1", "CLE1_0", "CLE1_0_1"),
        },
        {
            "out": "FW5_earth_classic_equipped.png",
            "tex": "Texture2D/FishWarrior5_1.png",
            "key": ("resources.assets", 231),
            "glb": r"PrefabHierarchyObject\FishWarrior5_BK.glb",
            "node": "FishWarrior",
            "hide": (),
        },
        {
            "out": "FW5_earth_classic_bare.png",
            "tex": "Texture2D/FishWarrior5_1.png",
            "key": ("resources.assets", 231),
            "glb": r"PrefabHierarchyObject\FishWarrior5_BK.glb",
            "node": "FishWarrior",
            "hide": ("Helmet", "Plackart", "Weapon"),
        },
        {
            "out": "FW5_earth_hd.png",
            "tex": "Texture2D/F5.png",
            "key": ("resources.assets", 299),
            "glb": r"PrefabHierarchyObject\FishWarrior5_BK.glb",
            "node": "F5",
            "hide_patterns": [r"^E1_[1-4]_", r"^EC2_[1-4]_"],
        },
    ]

    fw_ass_dir = os.path.join(OUT_DIR, "ngu-chien", "assembled")
    os.makedirs(fw_ass_dir, exist_ok=True)
    for spec in fw_rigs:
        im = assemble_rig(
            spec["tex"],
            spec["key"],
            spec["glb"],
            spec["node"],
            all_sprites,
            hide_parts=spec.get("hide", ()),
            hide_patterns=spec.get("hide_patterns", ()),
            export_parts_dir=pdir(spec["out"][:-4]),
        )
        im.save(os.path.join(fw_ass_dir, spec["out"]))
        manifest["ngu_chien"]["assembled"].append({"name": spec["out"][:-4], "path": f"ngu-chien/assembled/{spec['out']}", "size": list(im.size)})

    # HD basic-equipped assemblies (native HD Helmet + Plackart + Weapon aligned on FW1/FW2/FW5)
    hd_basic_specs = [
        {
            "out": "FW1_metal_hd_basic.png",
            "glb": r"PrefabHierarchyObject\FishWarrior1_BK.glb",
            "body_tex": "Texture2D/FishWarrior1_1.png",
            "body_key": ("resources.assets", 237),
            "body_path": ("Sprite", "FishWarrior"),
            "hide": ("CloseEye", "Helmet", "Plackart", "Weapon"),
            "front": ("Hand",),
            "equip": [
                {"tex": "Texture2D/Plackart1.png", "key": ("resources.assets", 310), "sprite": "Plackart1", "pose": (16.0, -3.0, 0.03, 12.2, 12.2)},
                {"tex": "Texture2D/Helmet1.png",   "key": ("resources.assets", 302), "sprite": "Helmet1",   "pose": (64.0, 26.0, 0.08, 17.0, 17.0)},
                {"tex": "Texture2D/Weapon1_0.png", "key": ("resources.assets", 261), "sprite": "Weapon",    "pose": (46.0, -52.0, -0.22, 22.0, 22.0)},
            ],
        },
        {
            "out": "FW2_wood_hd_basic.png",
            "glb": r"PrefabHierarchyObject\FishWarrior2_0.glb",
            "body_tex": "Texture2D/F2.png",
            "body_key": ("resources.assets", 222),
            "body_path": ("Sprite", "F2"),
            "hide": ("B_2", "M1_2", "E1_1", "E1_2", "E1_3", "E1_1_1", "E1_2_1", "E1_3_1", "CLE1_0", "CLE1_0_1"),
            "front": ("H1", "H2"),
            "equip": [
                {"tex": "Texture2D/Plackart2_0.png", "key": ("resources.assets", 262), "sprite": "N",       "pose": (-10.0, 4.0, 0.08, 33.0, 31.0)},
                {"tex": "Texture2D/Helmet2_0.png",   "key": ("resources.assets", 280), "sprite": "N",       "pose": (63.0, 56.0, 0.06, 26.0, 26.0)},
                {"tex": "Texture2D/Weapon2_0.png",   "key": ("resources.assets", 290), "sprite": "Layer 1", "pose": (24.0, -64.0, 0.14, 19.0, 19.0)},
            ],
        },
        {
            "out": "FW5_earth_hd_basic.png",
            "glb": r"PrefabHierarchyObject\FishWarrior5_BK.glb",
            "body_tex": "Texture2D/F5.png",
            "body_key": ("resources.assets", 299),
            "body_path": ("Sprite", "F5"),
            "hide_patterns": [r"^E1_[1-4]_", r"^EC2_[1-4]_"],
            "front": ("H1", "H2"),
            "equip": [
                {"tex": "Texture2D/Plackart5_0.png", "key": ("resources.assets", 257), "sprite": "Layer 1", "pose": (-2.0, -34.0, 0.0, 25.5, 27.5)},
                {"tex": "Texture2D/Helmet5_1.png",   "key": ("resources.assets", 236), "sprite": "Layer 1", "pose": (78.0, 48.0, -0.05, 26.0, 26.0)},
                {"tex": "Texture2D/Weapon5_0.png",   "key": ("resources.assets", 292), "sprite": "Layer 2", "pose": (42.0, -66.0, -0.45, 20.0, 20.0)},
            ],
        },
    ]
    for spec in hd_basic_specs:
        im = assemble_equipped_warrior(
            spec["glb"],
            spec["body_tex"],
            spec["body_key"],
            spec["body_path"],
            spec["equip"],
            all_sprites,
            hide_parts=spec.get("hide", ()),
            hide_patterns=spec.get("hide_patterns", ()),
            front_body_parts=spec.get("front", ()),
        )
        im.save(os.path.join(fw_ass_dir, spec["out"]))
        manifest["ngu_chien"]["assembled"].append({"name": spec["out"][:-4], "path": f"ngu-chien/assembled/{spec['out']}", "size": list(im.size)})

    # Basic starter-gear cutouts for FW3 (Thuy Ngu) & FW4 (Hoa Ngu) whose 2D rigs live in remote Addressables
    for out_fn, src_fn, mode in (
        ("FW3_water_basic.png", "thuy-ngu.png", "thuy"),
        ("FW4_fire_basic.png", "hoa-ngu.png", "hoa"),
    ):
        src_card = os.path.join(ROOT, "assets", "ngu-chien", src_fn)
        if os.path.exists(src_card):
            im = extract_basic_warrior_cutout(src_card, os.path.join(fw_ass_dir, out_fn), mode)
            manifest["ngu_chien"]["assembled"].append({"name": out_fn[:-4], "path": f"ngu-chien/assembled/{out_fn}", "size": list(im.size)})

    # HD basic FW3 (programmatic native HD Weapon/Helmet + crisp upscaled body) & FW4 (remastered in tools/remaster_src/)
    remaster_dir = os.path.join(ROOT, "tools", "remaster_src")
    fw3_rm = os.path.join(remaster_dir, "fw3_water_hd.jpg")
    fw3_hd_out = os.path.join(fw_ass_dir, "FW3_water_hd_basic.png")
    if os.path.exists(fw3_rm):
        im = extract_chroma_magenta(fw3_rm, fw3_hd_out)
    else:
        im = build_fw3_water_hd_basic(os.path.join(fw_ass_dir, "FW3_water_basic.png"), fw3_hd_out)
    manifest["ngu_chien"]["assembled"].append({"name": "FW3_water_hd_basic", "path": "ngu-chien/assembled/FW3_water_hd_basic.png", "size": list(im.size)})

    fw4_rm = os.path.join(remaster_dir, "fw4_fire_hd.jpg")
    fw4_hd_out = os.path.join(fw_ass_dir, "FW4_fire_hd_basic.png")
    if os.path.exists(fw4_rm):
        im = extract_chroma_magenta(fw4_rm, fw4_hd_out)
        manifest["ngu_chien"]["assembled"].append({"name": "FW4_fire_hd_basic", "path": "ngu-chien/assembled/FW4_fire_hd_basic.png", "size": list(im.size)})

    # ------------------------------------------------------------------ 2B. PAPER-DOLL RIGS + 25 TIER-EQUIPPED WARRIORS
    pd_dir = os.path.join(OUT_DIR, "ngu-chien", "paperdoll")
    starter_dir = os.path.join(pd_dir, "starter")
    tiers_dir = os.path.join(OUT_DIR, "ngu-chien", "equipped-tiers")
    os.makedirs(pd_dir, exist_ok=True)
    os.makedirs(starter_dir, exist_ok=True)
    os.makedirs(tiers_dir, exist_ok=True)

    pd_infos: dict[int, dict] = {}
    glb_pd_specs = [
        {
            "fwId": 1,
            "prefix": "FW1_metal",
            "glb": r"PrefabHierarchyObject\FishWarrior1_BK.glb",
            "body_tex": "Texture2D/FishWarrior1_1.png",
            "body_key": ("resources.assets", 237),
            "body_path": ("Sprite", "FishWarrior"),
            "hide": ("CloseEye", "Helmet", "Plackart", "Weapon"),
            "front": ("Hand",),
            "margin": (180, 150),
            "equip_map": {
                "plackart": {"tex": "Texture2D/Plackart1.png", "key": ("resources.assets", 310), "sprite": "Plackart1", "pose": (16.0, -3.0, 0.03, 12.2, 12.2)},
                "helmet":   {"tex": "Texture2D/Helmet1.png",   "key": ("resources.assets", 302), "sprite": "Helmet1",   "pose": (64.0, 26.0, 0.08, 17.0, 17.0)},
                "weapon":   {"tex": "Texture2D/Weapon1_0.png", "key": ("resources.assets", 261), "sprite": "Weapon",    "pose": (46.0, -52.0, -0.22, 22.0, 22.0)},
            },
        },
        {
            "fwId": 2,
            "prefix": "FW2_wood",
            "glb": r"PrefabHierarchyObject\FishWarrior2_0.glb",
            "body_tex": "Texture2D/F2.png",
            "body_key": ("resources.assets", 222),
            "body_path": ("Sprite", "F2"),
            "hide": ("B_2", "M1_2", "E1_1", "E1_2", "E1_3", "E1_1_1", "E1_2_1", "E1_3_1", "CLE1_0", "CLE1_0_1"),
            "front": ("H1", "H2"),
            "margin": (180, 150),
            "equip_map": {
                "plackart": {"tex": "Texture2D/Plackart2_0.png", "key": ("resources.assets", 262), "sprite": "N",       "pose": (-10.0, 4.0, 0.08, 33.0, 31.0)},
                "helmet":   {"tex": "Texture2D/Helmet2_0.png",   "key": ("resources.assets", 280), "sprite": "N",       "pose": (63.0, 56.0, 0.06, 26.0, 26.0)},
                "weapon":   {"tex": "Texture2D/Weapon2_0.png",   "key": ("resources.assets", 290), "sprite": "Layer 1", "pose": (24.0, -64.0, 0.14, 19.0, 19.0)},
            },
        },
        {
            "fwId": 5,
            "prefix": "FW5_earth",
            "glb": r"PrefabHierarchyObject\FishWarrior5_BK.glb",
            "body_tex": "Texture2D/F5.png",
            "body_key": ("resources.assets", 299),
            "body_path": ("Sprite", "F5"),
            "hide_patterns": [r"^E1_[1-4]_", r"^EC2_[1-4]_"],
            "front": ("H1", "H2"),
            "margin": (190, 150),
            "equip_map": {
                "plackart": {"tex": "Texture2D/Plackart5_0.png", "key": ("resources.assets", 257), "sprite": "Layer 1", "pose": (-2.0, -34.0, 0.0, 25.5, 27.5)},
                "helmet":   {"tex": "Texture2D/Helmet5_1.png",   "key": ("resources.assets", 236), "sprite": "Layer 1", "pose": (78.0, 48.0, -0.05, 26.0, 26.0)},
                "weapon":   {"tex": "Texture2D/Weapon5_0.png",   "key": ("resources.assets", 292), "sprite": "Layer 2", "pose": (42.0, -66.0, -0.45, 20.0, 20.0)},
            },
        },
    ]
    for gspec in glb_pd_specs:
        pd_infos[gspec["fwId"]] = export_glb_paperdoll(gspec, all_sprites, pd_dir, starter_dir)

    pd_infos[3] = export_fw3_paperdoll(os.path.join(fw_ass_dir, "FW3_water_basic.png"), pd_dir, starter_dir)
    pd_infos[4] = export_fw4_paperdoll(fw4_hd_out, pd_dir, starter_dir)

    # Calibrated tier equipment anchors (for extracted-assets/trang-bi/icons/{slot}/ icons)
    def tier_from_starter(st: dict, scale_m: float = 1.18, sq: bool = True, dx: float = 0.0, dy: float = 0.0) -> dict:
        bw = st["boxW"] * scale_m
        bh = st["boxH"] * scale_m
        if sq:
            side = max(bw, bh)
            bw, bh = side, side
        return {"cx": round(st["cx"] + dx, 4), "cy": round(st["cy"] + dy, 4), "boxW": round(bw, 4), "boxH": round(bh, 4), "rotDeg": st["rotDeg"]}

    fw1_st = pd_infos[1]["starterAnchors"]
    fw2_st = pd_infos[2]["starterAnchors"]
    fw3_st = pd_infos[3]["starterAnchors"]
    fw4_st = pd_infos[4]["starterAnchors"]
    fw5_st = pd_infos[5]["starterAnchors"]

    tier_anchors = {
        1: {
            "weaponOverHand": False,
            "plackart": tier_from_starter(fw1_st["plackart"], 1.16, sq=True, dy=0.008),
            "helmet":   tier_from_starter(fw1_st["helmet"], 1.18, sq=True),
            "weapon":   {"cx": round(fw1_st["weapon"]["cx"] - 0.015, 4), "cy": round(fw1_st["weapon"]["cy"] - 0.004, 4), "boxW": round(fw1_st["weapon"]["boxW"] * 1.18, 4), "boxH": 0.20, "rotDeg": fw1_st["weapon"]["rotDeg"]},
        },
        2: {
            "weaponOverHand": True,
            "plackart": tier_from_starter(fw2_st["plackart"], 1.24, sq=True),
            "helmet":   tier_from_starter(fw2_st["helmet"], 1.24, sq=True),
            "weapon":   {"cx": round(fw2_st["weapon"]["cx"] + 0.004, 4), "cy": round(fw2_st["weapon"]["cy"] + 0.008, 4), "boxW": round(fw2_st["weapon"]["boxW"] * 1.28, 4), "boxH": round(fw2_st["weapon"]["boxH"] * 1.25, 4), "rotDeg": fw2_st["weapon"]["rotDeg"]},
        },
        3: {
            "weaponOverHand": False,
            "plackart": {"cx": 0.505, "cy": 0.505, "boxW": 0.34, "boxH": 0.34, "rotDeg": -6.0},
            "helmet":   {"cx": 0.695, "cy": 0.355, "boxW": 0.27, "boxH": 0.27, "rotDeg": 4.0},
            "weapon":   {"cx": round(fw3_st["weapon"]["cx"] + 0.025, 4), "cy": round(fw3_st["weapon"]["cy"] - 0.008, 4), "boxW": round(fw3_st["weapon"]["boxW"] * 1.16, 4), "boxH": 0.22, "rotDeg": fw3_st["weapon"]["rotDeg"]},
        },
        4: {
            "weaponOverHand": False,
            "plackart": {"cx": 0.435, "cy": 0.568, "boxW": 0.46, "boxH": 0.43, "rotDeg": 0.0},
            "helmet":   {"cx": 0.580, "cy": 0.305, "boxW": 0.45, "boxH": 0.38, "rotDeg": 5.0},
            "weapon":   {"cx": round(fw4_st["weapon"]["cx"] + 0.015, 4), "cy": round(fw4_st["weapon"]["cy"] + 0.012, 4), "boxW": 0.66, "boxH": 0.24, "rotDeg": -129.0},
        },
        5: {
            "weaponOverHand": False,
            "plackart": tier_from_starter(fw5_st["plackart"], 1.22, sq=True, dx=-0.005),
            "helmet":   tier_from_starter(fw5_st["helmet"], 1.22, sq=True),
            "weapon":   {"cx": round(fw5_st["weapon"]["cx"] - 0.015, 4), "cy": round(fw5_st["weapon"]["cy"] - 0.010, 4), "boxW": round(fw5_st["weapon"]["boxW"] * 1.16, 4), "boxH": 0.20, "rotDeg": fw5_st["weapon"]["rotDeg"]},
        },
    }

    rig_export = {}
    elem_slugs = {1: "metal", 2: "wood", 3: "water", 4: "fire", 5: "earth"}
    for fw_id in range(1, 6):
        pdi = pd_infos[fw_id]
        rig_export[str(fw_id)] = {
            **pdi,
            "weaponOverHand": tier_anchors[fw_id]["weaponOverHand"],
            "tierAnchors": {
                "plackart": tier_anchors[fw_id]["plackart"],
                "helmet": tier_anchors[fw_id]["helmet"],
                "weapon": tier_anchors[fw_id]["weapon"],
            },
        }
    with open(os.path.join(pd_dir, "rig.json"), "w", encoding="utf-8") as fh:
        json.dump(rig_export, fh, ensure_ascii=False, indent=2)
    manifest["ngu_chien"]["paperdoll"] = rig_export

    manifest["ngu_chien"]["equipped_tiers"] = []
    icons_root = os.path.join(RES_DIR, "images", "equipments")
    for fw_id in range(1, 6):
        slug = elem_slugs[fw_id]
        for t in range(1, 6):
            rar = t  # showcase rarities 1..5 cleanly per tier
            h_im = Image.open(os.path.join(icons_root, "helmet", f"Helmet{fw_id}_{t}_1_{rar}.png")).convert("RGBA")
            p_im = Image.open(os.path.join(icons_root, "plackart", f"Plackart{fw_id}_{t}_2_{rar}.png")).convert("RGBA")
            w_im = Image.open(os.path.join(icons_root, "weapon", f"Weapon{fw_id}_{t}_3_{rar}.png")).convert("RGBA")
            comp = compose_paperdoll_warrior(
                pd_infos[fw_id],
                tier_anchors[fw_id],
                {"helmet": h_im, "plackart": p_im, "weapon": w_im},
                is_starter=False,
            )
            out_name = f"FW{fw_id}_{slug}_T{t}.png"
            comp.save(os.path.join(tiers_dir, out_name))
            manifest["ngu_chien"]["equipped_tiers"].append({
                "name": out_name[:-4],
                "fwId": fw_id,
                "tier": t,
                "path": f"ngu-chien/equipped-tiers/{out_name}",
                "size": list(comp.size),
            })

    # 11 Ngư Chiến Skins: 5 Dragon1 + 5 Snake1 + TuaRua
    skins_dir = os.path.join(OUT_DIR, "ngu-chien", "skins")
    os.makedirs(skins_dir, exist_ok=True)

    dragon_keys = {1: 229, 2: 223, 3: 247, 4: 298, 5: 259}
    for n in range(1, 6):
        fname = f"FW{n}_Dragon1.png"
        im = assemble_rig(
            f"Texture2D/FishWarrior{n}_dragon1.png",
            ("resources.assets", dragon_keys[n]),
            rf"Resources\prefabs\boss\BossDragon{n}.glb",
            "Boss",
            all_sprites,
            require_parts=("Body", "Face"),
            hide_parts=("LE1", "LE2", "LE3"),  # keep LE4 (open eye)
            export_parts_dir=pdir(fname[:-4]),
        )
        im.save(os.path.join(skins_dir, fname))
        manifest["ngu_chien"]["skins"].append({"name": fname[:-4], "path": f"ngu-chien/skins/{fname}", "size": list(im.size)})

    snake_keys = {1: 225, 2: 294, 3: 301, 4: 245, 5: 300}
    for n in range(1, 6):
        fname = f"FW{n}_Snake1.png"
        im = assemble_rig(
            f"Texture2D/Fishwarrior{n}_Snake1.png",
            ("resources.assets", snake_keys[n]),
            rf"Resources\prefabs\boss\BossSnake{n}.glb",
            "Boss",
            all_sprites,
            require_parts=("Body", "Face"),
            hide_parts=(
                "LE1_1", "LE1_2", "LE1_3", "LE1_4",
                "LE2_1", "LE2_2", "LE2_3", "LE2_4",
                "Mouth2", "Mouth3", "Mouth4", "Mouth5",
                "M2", "M3",
            ),
            export_parts_dir=pdir(fname[:-4]),
        )
        im.save(os.path.join(skins_dir, fname))
        manifest["ngu_chien"]["skins"].append({"name": fname[:-4], "path": f"ngu-chien/skins/{fname}", "size": list(im.size)})

    # TuaRua skin
    im = assemble_rig(
        "Texture2D/TuaRua.png",
        ("resources.assets", 240),
        r"Resources\prefabs\boss\BossTuaRua.glb",
        "TuaRua",
        all_sprites,
        require_parts=("Head", "L1"),
        hide_parts=("L_E_L1", "L_E_L2", "L_E_L3", "R_E_L1", "R_E_L2", "R_E_L3"),
        export_parts_dir=pdir("TuaRua"),
    )
    im.save(os.path.join(skins_dir, "TuaRua.png"))
    manifest["ngu_chien"]["skins"].append({"name": "TuaRua", "path": "ngu-chien/skins/TuaRua.png", "size": list(im.size)})

    # ------------------------------------------------------------------ 3. TRANG BI
    eq_src = os.path.join(RES_DIR, "images", "equipments")
    eq_dst = os.path.join(OUT_DIR, "trang-bi", "icons")
    for sub in ("helmet", "plackart", "weapon", "ring", "bracelet", "belt", "necklace", "skin", "jadeseal"):
        sdir = os.path.join(eq_src, sub)
        ddir = os.path.join(eq_dst, sub)
        os.makedirs(ddir, exist_ok=True)
        copied = []
        for fn in sorted(os.listdir(sdir)):
            if not fn.lower().endswith(".png"):
                continue
            if re.search(r" \d+\.png$", fn):  # skip AssetRipper duplicate files like 'Weapon1_2_3_1 1.png'
                continue
            copy_clean(os.path.join(sdir, fn), os.path.join(ddir, fn))
            copied.append(f"trang-bi/icons/{sub}/{fn}")
        manifest["trang_bi"]["icons"][sub] = copied

    # Wearable single sprites (tight-cropped)
    wear_dir = os.path.join(OUT_DIR, "trang-bi", "wearable")
    wear_items = [
        ("helmet", "Helmet1.png", "Texture2D/Helmet1.png"),
        ("helmet", "Helmet2_0.png", "Texture2D/Helmet2_0.png"),
        ("helmet", "Helmet4.png", "Images/Equipment/Helmet/Helmet4.png"),
        ("helmet", "Helmet5_1.png", "Texture2D/Helmet5_1.png"),
        ("plackart", "Plackart1.png", "Texture2D/Plackart1.png"),
        ("plackart", "Plackart2_0.png", "Texture2D/Plackart2_0.png"),
        ("plackart", "Plackart5_0.png", "Texture2D/Plackart5_0.png"),
        ("weapon", "Weapon1_0.png", "Texture2D/Weapon1_0.png"),
        ("weapon", "Weapon2_0.png", "Texture2D/Weapon2_0.png"),
        ("weapon", "Weapon3_0.png", "Images/Equipment/Weapons/Weapon3_0.png"),
        ("weapon", "Weapon4_0.png", "Images/Equipment/Weapons/Weapon4_0.png"),
        ("weapon", "Weapon5_0.png", "Texture2D/Weapon5_0.png"),
        ("weapon", "Tuarua_Weapon2.png", "Texture2D/Tuarua_Weapon2.png"),
    ]
    for cat, out_fn, rel_src in wear_items:
        dst = os.path.join(wear_dir, cat, out_fn)
        save_tight(os.path.join(SRC_ASSETS, rel_src), dst, pad=4)
        manifest["trang_bi"]["wearable"][cat].append(f"trang-bi/wearable/{cat}/{out_fn}")

    # Helmet3_0_1_1 (no Sprite JSONs because it came from an AssetBundle; export sliced parts)
    h3_parts = extract_connected_parts(
        os.path.join(SRC_ASSETS, "Images", "Equipment", "Helmet", "Helmet3_0_1_1.png"),
        os.path.join(wear_dir, "helmet", "Helmet3_0_1_1_parts"),
        prefix="helmet3",
    )
    manifest["trang_bi"]["wearable"]["helmet"].append({
        "name": "Helmet3_0_1_1_parts",
        "path": "trang-bi/wearable/helmet/Helmet3_0_1_1_parts",
        "partsCount": len(h3_parts),
    })

    # Wings (Wing_1_5, Wing_2_5_5, Wing_3_5_1..5)
    wings_dir = os.path.join(wear_dir, "wings")
    os.makedirs(wings_dir, exist_ok=True)

    im = assemble_rig(
        "Texture2D/Wing1_5.png",
        ("resources.assets", 232),
        r"Resources\prefabs\boss\BossDragon1.glb",
        "Wing",
        all_sprites,
        require_parts=("L", "LS", "R", "RS"),
        export_parts_dir=pdir("Wing_1_5"),
    )
    im.save(os.path.join(wings_dir, "Wing_1_5.png"))
    manifest["trang_bi"]["wearable"]["wings"].append({"name": "Wing_1_5", "path": "trang-bi/wearable/wings/Wing_1_5.png", "size": list(im.size)})

    im = assemble_rig(
        "Texture2D/Wing_2_5_5.png",
        ("cab-924c462a492fd42d0aab0c2590c570d5", 8471562574418276183),
        r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_2_5_5.glb",
        "Wing",
        all_sprites,
        require_parts=("W1", "WS1", "W2", "WS2"),
        export_parts_dir=pdir("Wing_2_5_5"),
    )
    im.save(os.path.join(wings_dir, "Wing_2_5_5.png"))
    manifest["trang_bi"]["wearable"]["wings"].append({"name": "Wing_2_5_5", "path": "trang-bi/wearable/wings/Wing_2_5_5.png", "size": list(im.size)})

    fairy_pairs = [
        ("Wing_3_5_1.png", "NearUpper.png", "NearLower_0.png", r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_3_5_1.glb"),
        ("Wing_3_5_2.png", "NearUpper_3.png", "NearLower_1.png", r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_3_5_2.glb"),
        ("Wing_3_5_3.png", "NearUpper_2.png", "NearLower.png", r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_3_5_3.glb"),
        ("Wing_3_5_4.png", "NearUpper_0.png", "NearLower_3.png", r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_3_5_4.glb"),
        ("Wing_3_5_5.png", "NearUpper_1.png", "NearLower_2.png", r"GameAssets\Prefabs\Equipment\JadeSeal\Wing_3_5_5.glb"),
    ]
    for out_fn, up_fn, lo_fn, glb_rel in fairy_pairs:
        im = assemble_fairy_wing(up_fn, lo_fn, glb_rel)
        im.save(os.path.join(wings_dir, out_fn))
        manifest["trang_bi"]["wearable"]["wings"].append({"name": out_fn[:-4], "path": f"trang-bi/wearable/wings/{out_fn}", "size": list(im.size)})

    # ------------------------------------------------------------------ 4. BONUS BOSSES & MONSTERS
    boss_dir = os.path.join(OUT_DIR, "boss-quai")
    os.makedirs(boss_dir, exist_ok=True)

    # Order helper for Boss1 where Body is first in GLB children but belongs behind Head/Legs/Eyes
    def boss1_order(draw_list):
        body = [x for x in draw_list if x[0] == "Body"]
        rest = [x for x in draw_list if x[0] != "Body"]
        return body + rest

    boss_rigs = [
        {
            "out": "Boss1_Crab.png",
            "tex": "Texture2D/Boss1.png",
            "key": ("resources.assets", 297),
            "glb": r"Resources\prefabs\boss\Boss1.glb",
            "node": "Boss",
            "require": ("Head", "Body"),
            "hide": ("CloseEye", "CloseEye_1"),
            "order": boss1_order,
        },
        {
            "out": "BossHoangKim.png",
            "tex": "Texture2D/Boss2.png",
            "key": ("resources.assets", 279),
            "glb": r"Resources\prefabs\boss\BossHoangKim.glb",
            "node": "Boss",
            "require": ("Helmet", "Weapon"),
        },
        {
            "out": "BossServer_Leviathan.png",
            "tex": "Texture2D/BossSV.png",
            "key": ("resources.assets", 255),
            "glb": r"Resources\prefabs\boss\BossServer.glb",
            "node": "BossSV",
            "require": ("Body", "SBG"),
            "hide_patterns": [r"^CLE[1-3]$", r"^CRE[1-3]$"],
        },
        {
            "out": "BossShrimp.png",
            "tex": "Texture2D/BossShrimp.png",
            "key": ("resources.assets", 286),
            "glb": r"Resources\prefabs\boss\BossShrimp.glb",
            "node": "BossShrimp",
            "require": ("Head", "Body_1"),
            "hide_patterns": [r"^EyeClosed_"],
        },
        {
            "out": "BossPiPi.png",
            "tex": "Texture2D/Pipi.png",
            "key": ("resources.assets", 277),
            "glb": r"Resources\prefabs\boss\BossPiPi.glb",
            "node": "Pipi",
            "require": ("1_Head",),
            "hide_patterns": [r"_EC\d+_\d+$"],
        },
        {
            "out": "BossPiPiBaby.png",
            "tex": "Texture2D/BossPiPiBaby.png",
            "key": ("resources.assets", 233),
            "glb": r"Resources\prefabs\boss\enemy\PipiBaby.glb",
            "node": "BossPiPiBaby",
            "require": ("Body", "Crown"),
            "hide": ("EC1", "EC2", "EC3", "WC1", "WC2", "WC3"),
            "hide_patterns": [r"^[LR]T\d+$"],
        },
        {
            "out": "Mermaid.png",
            "tex": "Texture2D/Mermaid.png",
            "key": ("sharedassets13.assets", 3),
            "glb": r"SceneHierarchyObject\EventMidAutumnFestival.glb",
            "node": "Mermaid",
            "require": ("Crown", "CaudalFin"),
            "hide_patterns": [r"^Eyelid", r"^Eyelib"],
        },
        {
            "out": "HacLan_F2_B1.png",
            "tex": "Texture2D/F2_B1.png",
            "key": ("resources.assets", 267),
            "glb": r"Resources\prefabs\boss\enemy\F2_B1.glb",
            "node": "F2_B",
            "require": ("B", "H1"),
        },
        {
            "out": "HacLan_F2_B2.png",
            "tex": "Texture2D/F2_B2.png",
            "key": ("resources.assets", 264),
            "glb": r"Resources\prefabs\boss\enemy\F2_B2.glb",
            "node": "F2_B",
            "require": ("F-B", "H1"),
        },
        {
            "out": "HacLan_F2_B3.png",
            "tex": "Texture2D/F2_B3.png",
            "key": ("resources.assets", 270),
            "glb": r"Resources\prefabs\boss\enemy\F2_B3.glb",
            "node": "F2_B",
            "require": ("B", "Bone1"),
        },
        {
            "out": "HacLan_F2_B4.png",
            "tex": "Texture2D/F2_B4.png",
            "key": ("resources.assets", 303),
            "glb": r"Resources\prefabs\boss\enemy\F2_B4.glb",
            "node": "F2_B",
            "require": ("B", "M"),
        },
        {
            "out": "HacLan_F3_B1.png",
            "tex": "Texture2D/F3_B1.png",
            "key": ("resources.assets", 251),
            "glb": r"Resources\prefabs\boss\enemy\F3_B1.glb",
            "node": "F3_B1",
            "require": ("B", "E1"),
            "hide_patterns": [r"^LE[12]_[123]$"],
        },
        {
            "out": "HacLan_F3_B2.png",
            "tex": "Texture2D/F3_B2.png",
            "key": ("resources.assets", 266),
            "glb": r"Resources\prefabs\boss\enemy\F3_B2.glb",
            "node": "F3_B2",
            "require": ("B", "E1"),
            "hide_patterns": [r"^CE[12]_[123]$"],
        },
        {
            "out": "BossServer_Minion_SE.png",
            "tex": "Texture2D/SE.png",
            "key": ("resources.assets", 242),
            "glb": r"Resources\prefabs\boss\enemy\server\SE.glb",
            "node": "SE",
            "require": ("B1", "T1"),
        },
        {
            "out": "HacLan_F1_Snake2.png",
            "tex": "Texture2D/Snake2.png",
            "key": ("resources.assets", 238),
            "glb": r"Resources\prefabs\boss\enemy\F1_Snake2.glb",
            "node": "Snake2",
            "require": ("Layer 4", "Layer 5"),
        },
    ]

    for spec in boss_rigs:
        im = assemble_rig(
            spec["tex"],
            spec["key"],
            spec["glb"],
            spec["node"],
            all_sprites,
            require_parts=spec.get("require", ()),
            hide_parts=spec.get("hide", ()),
            hide_patterns=spec.get("hide_patterns", ()),
            order_override=spec.get("order"),
            export_parts_dir=pdir(spec["out"][:-4]),
        )
        im.save(os.path.join(boss_dir, spec["out"]))
        manifest["boss_quai"].append({"name": spec["out"][:-4], "path": f"boss-quai/{spec['out']}", "size": list(im.size)})

    # Single-piece Snake1 monster
    save_tight(os.path.join(TEX_DIR, "Snake1.png"), os.path.join(boss_dir, "HacLan_F1_Snake1.png"), pad=6)
    manifest["boss_quai"].append({"name": "HacLan_F1_Snake1", "path": "boss-quai/HacLan_F1_Snake1.png"})

    # ------------------------------------------------------------------ 5. PREVIEW SHEETS
    prev_dir = os.path.join(OUT_DIR, "previews")
    ca_preview_items = [
        ("Assembled: Fish1", os.path.join(ca_ass_dir, "Fish1_sardine.png")),
        ("Assembled: Fish11", os.path.join(ca_ass_dir, "Fish11_angelfish.png")),
    ] + [
        (fn[:-4], os.path.join(cards_dst, fn))
        for fn in sorted(os.listdir(cards_dst))
    ]
    make_contact_sheet(ca_preview_items, os.path.join(prev_dir, "preview_ca_giong.png"), "Cá giống (Assembled + Cards)", cols=5, cell=210)

    ngu_preview_items = (
        [(fn[:-4], os.path.join(OUT_DIR, "ngu-chien", "full", fn)) for fn in sorted(os.listdir(os.path.join(OUT_DIR, "ngu-chien", "full")))]
        + [(fn[:-4], os.path.join(fw_ass_dir, fn)) for fn in sorted(os.listdir(fw_ass_dir))]
        + [(fn[:-4], os.path.join(skins_dir, fn)) for fn in sorted(os.listdir(skins_dir))]
    )
    make_contact_sheet(ngu_preview_items, os.path.join(prev_dir, "preview_ngu_chien_skins.png"), "Ngư Chiến & Skins (Full + Assembled + Dragon1 + Snake1 + TuaRua)", cols=6, cell=210)

    hd5_items = [
        (lbl, os.path.join(fw_ass_dir, fn))
        for lbl, fn in (
            ("Kim Ngư HD", "FW1_metal_hd_basic.png"),
            ("Mộc Ngư HD", "FW2_wood_hd_basic.png"),
            ("Thủy Ngư HD", "FW3_water_hd_basic.png"),
            ("Hỏa Ngư HD", "FW4_fire_hd_basic.png"),
            ("Thổ Ngư HD", "FW5_earth_hd_basic.png"),
        )
        if os.path.exists(os.path.join(fw_ass_dir, fn))
    ]
    if hd5_items:
        make_contact_sheet(hd5_items, os.path.join(prev_dir, "preview_5_ngu_chien_hd.png"), "5 Ngư Chiến Cơ Bản HD", cols=5, cell=240)

    wear_preview_items = []
    for sub in ("helmet", "plackart", "weapon", "wings"):
        sdir = os.path.join(wear_dir, sub)
        for fn in sorted(os.listdir(sdir)):
            fp = os.path.join(sdir, fn)
            if os.path.isfile(fp) and fn.endswith(".png"):
                wear_preview_items.append((f"{sub}: {fn[:-4]}", fp))
    make_contact_sheet(wear_preview_items, os.path.join(prev_dir, "preview_trang_bi_wings.png"), "Trang bị mặc & Cánh (Wearables + Wings)", cols=5, cell=210)

    boss_preview_items = [
        (fn[:-4], os.path.join(boss_dir, fn))
        for fn in sorted(os.listdir(boss_dir))
        if fn.endswith(".png")
    ]
    make_contact_sheet(boss_preview_items, os.path.join(prev_dir, "preview_boss_quai.png"), "Boss & Quái thủy tộc (Bonus)", cols=4, cell=240)

    # Preview 5 classes x (Co ban HD + Bac 1..5)
    grid_items = []
    elem_vi = {1: "Kim", 2: "Mộc", 3: "Thủy", 4: "Hỏa", 5: "Thổ"}
    for fw_id in (1, 2, 3, 4, 5):
        slug = elem_slugs[fw_id]
        vi = elem_vi[fw_id]
        grid_items.append((f"{vi} Cơ bản", os.path.join(fw_ass_dir, f"FW{fw_id}_{slug}_hd_basic.png")))
        for t in range(1, 6):
            grid_items.append((f"{vi} Bậc {t}", os.path.join(tiers_dir, f"FW{fw_id}_{slug}_T{t}.png")))
    make_contact_sheet(grid_items, os.path.join(prev_dir, "preview_ngu_chien_trang_bi_5tiers.png"), "Ngư Chiến & Trang Bị 5 Bậc (Cơ bản + Bậc 1..5)", cols=6, cell=210)

    # Preview all tier icons (Helmet/Plackart/Weapon T1..T5 for 5 classes + Accessories T1..T5)
    all_tier_icons = []
    for fw_id in (1, 2, 3, 4, 5):
        vi = elem_vi[fw_id]
        for sub, pref, tid, slbl in (("helmet", "Helmet", 1, "Mũ"), ("plackart", "Plackart", 2, "Giáp"), ("weapon", "Weapon", 3, "Vũ khí")):
            for t in range(1, 6):
                all_tier_icons.append((f"{vi} {slbl} B{t}", os.path.join(icons_root, sub, f"{pref}{fw_id}_{t}_{tid}_{t}.png")))
    for sub, pref, tid, slbl in (("ring", "Ring", 4, "Nhẫn"), ("bracelet", "Bracelet", 5, "Vòng tay"), ("belt", "Belt", 6, "Đai"), ("necklace", "Necklace", 6, "Dây chuyền")):
        for t in range(1, 6):
            all_tier_icons.append((f"{slbl} B{t}", os.path.join(icons_root, sub, f"{pref}0_{t}_{tid}_{t}.png")))
    make_contact_sheet(all_tier_icons, os.path.join(prev_dir, "preview_trang_bi_all_tiers.png"), "Kho Trang Bị Ngư Thủ (5 Bậc x 5 Hệ + Phụ Kiện)", cols=5, cell=170)

    # ------------------------------------------------------------------ 6. MANIFEST & README
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    total_icons = sum(len(v) for v in manifest["trang_bi"]["icons"].values())
    readme = f"""# Bộ Asset Cá · Ngư Chiến · Trang Bị (Đã trích xuất & ghép)

Nguồn: `Game assets/Assets` (bản dump AssetRipper IL2CPP).
Script tạo: `tools/extract_and_assemble_fish.py` (chạy kèm `--export-parts` nếu muốn tách riêng từng bộ phận rời của mỗi rig).

## Thống kê nhanh

| Nhóm | Số lượng | Thư mục |
|---|---|---|
| Cá giống (ghép từ rig 2D) | {len(manifest['ca_giong']['assembled'])} (Fish1, Fish11 + bộ phận Fish53) | `ca-giong/assembled/` |
| Cá giống (ảnh nguyên con từ MemoryFish) | {len(manifest['ca_giong']['cards'])} loài | `ca-giong/cards/` |
| Bộ phận cá / Nguyên liệu lai / Pet icon | {len(manifest['ca_giong']['parts'])} + {len(manifest['ca_giong']['breed_ingredients'])} + {len(manifest['ca_giong']['pet_icons'])} | `ca-giong/parts/`, `breed-ingredients/`, `pet-icons/` |
| Ngư Chiến nguyên con (full giáp 5 hệ) | {len(manifest['ngu_chien']['full'])} | `ngu-chien/full/` |
| Ngư Chiến ghép từ rig 2D | {len(manifest['ngu_chien']['assembled'])} (FW1, FW2 classic & HD, FW5 classic & HD) | `ngu-chien/assembled/` |
| Skin Ngư Chiến (ghép từ rig 2D) | {len(manifest['ngu_chien']['skins'])} (Dragon1 x5, Snake1 x5, TuaRua) | `ngu-chien/skins/` |
| Icon Trang bị & Skin & Ngọc ấn (đã lọc trùng) | {total_icons} | `trang-bi/icons/` |
| Trang bị mặc rời & Cánh ghép hoàn chỉnh | {len(manifest['trang_bi']['wearable']['helmet']) + len(manifest['trang_bi']['wearable']['plackart']) + len(manifest['trang_bi']['wearable']['weapon'])} trang bị + {len(manifest['trang_bi']['wearable']['wings'])} cánh | `trang-bi/wearable/` |
| Boss & Quái thủy tộc (bonus ghép từ rig 2D) | {len(manifest['boss_quai'])} | `boss-quai/` |

## Lưu ý về giới hạn của bản dump `Game assets`

- Bản dump hiện tại là bản APK/IL2CPP gốc chưa tải các gói **Unity Addressables từ server** (`fishassets`, `fishwarriorassets`, `petassets`).
- Vì vậy, đa số các loài cá cảnh/cá giống (`Fish2`–`Fish52`) và rig 2D gốc của `FishWarrior3` (Thủy Ngư) và `FishWarrior4` (Hỏa Ngư) **không có trong `Game assets/`** (riêng Thủy Ngư và Hỏa Ngư vẫn có bản nguyên con full giáp trong `ngu-chien/full/` và bản skin Dragon1/Snake1 trong `ngu-chien/skins/`).
- Xem ảnh tổng hợp nhanh tại `previews/preview_*.png`.
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)

    print(
        f"Done! ca_giong={len(manifest['ca_giong']['assembled'])}+{len(manifest['ca_giong']['cards'])} cards, "
        f"ngu_chien={len(manifest['ngu_chien']['full'])} full + {len(manifest['ngu_chien']['assembled'])} rig + {len(manifest['ngu_chien']['skins'])} skins, "
        f"equip_icons={total_icons}, wings={len(manifest['trang_bi']['wearable']['wings'])}, boss={len(manifest['boss_quai'])}"
    )


if __name__ == "__main__":
    main()
