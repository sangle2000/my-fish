"""Cắt bộ giao diện hồ sơ người chơi từ assets/tools/player_info.png (nền trắng) -> assets/ui/hud/*.png
Chạy: python tools/cut_hud.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'assets', 'tools', 'player_info.png')
OUT = os.path.join(ROOT, 'assets', 'ui', 'hud')
os.makedirs(OUT, exist_ok=True)

# tên theo vị trí (tâm x, tâm y) gần đúng trên ảnh gốc 2720x1530
SPOTS = {
    'profile': (224, 760), 'gold': (641, 600), 'pearl': (1098, 600), 'buff': (1832, 605),
    'foodbar': (2379, 600), 'wheel': (2648, 616),
    'gift': (586, 864), 'mail': (823, 867), 'quest': (1033, 861), 'diary': (1293, 861),
    'horn': (1545, 854), 'camera': (1812, 873), 'swords': (2075, 853), 'fishava': (2342, 857),
}
MAXW = {'profile': 300, 'gold': 300, 'pearl': 360, 'buff': 480, 'foodbar': 300, 'wheel': 120}

a = np.array(Image.open(SRC).convert('RGB')).astype(np.int32)
dist = np.sqrt(((255 - a) ** 2).sum(2))          # khoảng cách tới màu trắng
core = dist > 40
core = nd.binary_closing(core, iterations=3)
core = nd.binary_fill_holes(core)
lab, n = nd.label(core)
sizes = nd.sum(core, lab, range(1, n + 1))
objs = nd.find_objects(lab)
big = [i + 1 for i, s in enumerate(sizes) if s > 800]
small = [i + 1 for i, s in enumerate(sizes) if 40 < s <= 800]

def center(i):
    sl = objs[i - 1]
    return ((sl[1].start + sl[1].stop) / 2, (sl[0].start + sl[0].stop) / 2)

# gán mỗi mảng lớn cho tên gần nhất
owner = {}
for i in big:
    cx, cy = center(i)
    name = min(SPOTS, key=lambda k: (SPOTS[k][0] - cx) ** 2 + (SPOTS[k][1] - cy) ** 2)
    owner.setdefault(name, []).append(i)
# mảng nhỏ (tia loa, chấm...) gắn vào icon nếu nằm sát khung của icon đó
for i in small:
    cx, cy = center(i)
    for name, ids in owner.items():
        x0 = min(objs[j - 1][1].start for j in ids) - 30; x1 = max(objs[j - 1][1].stop for j in ids) + 30
        y0 = min(objs[j - 1][0].start for j in ids) - 30; y1 = max(objs[j - 1][0].stop for j in ids) + 30
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            ids.append(i); break

assert set(owner) == set(SPOTS), sorted(owner)
rgba = np.dstack([a, np.full(a.shape[:2], 255)]).astype(np.uint8)
for name, ids in owner.items():
    m = np.isin(lab, ids)
    m = nd.binary_erosion(m, iterations=1)          # bỏ viền trắng lem
    soft = nd.gaussian_filter(m.astype(float), 1.0)
    ys, xs = np.where(m)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), ys.max() + pad + 1
    x0, x1 = max(0, xs.min() - pad), xs.max() + pad + 1
    crop = rgba[y0:y1, x0:x1].copy()
    crop[:, :, 3] = (np.clip(soft[y0:y1, x0:x1] * 1.6 - 0.3, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(crop)
    mw = MAXW.get(name, 160)
    if img.width > mw or img.height > mw:
        img.thumbnail((mw, mw), Image.LANCZOS)
    img.save(os.path.join(OUT, name + '.png'), optimize=True)
    print(name, img.size, 'from', (x0, y0, x1, y1))

# xóa phần vàng vẽ sẵn trong rãnh thanh (game tự vẽ thanh đầy động)
def clear_fill(name, box, ref_x, ref_name=None):
    p = os.path.join(OUT, name + '.png')
    im = np.array(Image.open(p)).astype(np.int32)
    src = np.array(Image.open(os.path.join(OUT, (ref_name or name) + '.png'))).astype(np.int32)
    x0, y0, x1, y1 = box
    for y in range(y0, y1):
        ref = src[min(y, src.shape[0] - 1), ref_x, :3]
        for x in range(x0, x1):
            r, g, b, al = im[y, x]
            if al > 0 and r > b - 10:   # vàng / cam và viền pha (rãnh xanh luôn có r < b)
                im[y, x, :3] = ref
    Image.fromarray(im.astype(np.uint8)).save(p, optimize=True)

clear_fill('profile', (68, 246, 165, 290), 190)
# thanh thức ăn và thanh vàng cắt ra cùng kích thước: chép nguyên rãnh trống của thanh vàng sang
fp = os.path.join(OUT, 'foodbar.png')
food = np.array(Image.open(fp)); gold = np.array(Image.open(os.path.join(OUT, 'gold.png')))
assert food.shape == gold.shape
reg = (slice(14, 72), slice(84, 290))
g = gold[reg].astype(np.int32)
slot = (g[..., 3] > 200) & (g[..., 0] < g[..., 2] - 10)
food[reg][slot] = gold[reg][slot]
Image.fromarray(food).save(fp, optimize=True)
