"""Cắt bộ icon công cụ từ assets/tools/image.png thành từng file trong assets/ui/.
Chạy: python tools/cut_icons.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'assets', 'tools', 'image.png')
OUT = os.path.join(ROOT, 'assets', 'ui')
NAMES = ['shop', 'bag', 'train', 'breed', 'cursor', 'feed', 'net', 'map']  # trái -> phải
MAX = 192
os.makedirs(OUT, exist_ok=True)

im = Image.open(SRC).convert('RGBA')
a = np.array(im)
alpha = a[:, :, 3]
solid = alpha > 120
# bỏ hạt nhiễu: chỉ giữ các mảng đủ lớn
lab, n = ndimage.label(solid)
sizes = ndimage.sum(solid, lab, range(1, n + 1))
keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= 1500]
keep = np.isin(lab, keep_ids)
# các icon nằm trên một hàng: tách theo cột
cols = keep.any(axis=0)
runs, start = [], None
for x, v in enumerate(cols):
    if v and start is None:
        start = x
    if not v and start is not None:
        runs.append((start, x)); start = None
if start is not None:
    runs.append((start, len(cols)))
# gộp các khúc cách nhau ít (trái tim tách rời khỏi bể)
merged = []
for r in runs:
    if merged and r[0] - merged[-1][1] < 25:
        merged[-1] = (merged[-1][0], r[1])
    else:
        merged.append(r)
merged = [r for r in merged if r[1] - r[0] > 60]

# mỗi icon = một nhóm mảng liền; khúc quá rộng (vợt + bản đồ chồng cột) thì tách theo 2 mảng lớn nhất
groups = []  # danh sách mặt nạ
for x0, x1 in merged:
    ids = [i for i in np.unique(lab[:, x0:x1]) if i in keep_ids]
    if x1 - x0 < 450:
        groups.append(np.isin(lab, ids)); continue
    ids.sort(key=lambda i: -sizes[i - 1])
    cx = {i: ndimage.center_of_mass(lab == i)[1] for i in ids}
    seeds = sorted(ids[:2], key=lambda i: cx[i])
    parts = {s: [s] for s in seeds}
    for i in ids[2:]:
        parts[min(seeds, key=lambda s: abs(cx[s] - cx[i]))].append(i)
    for s in seeds:
        groups.append(np.isin(lab, parts[s]))
print('found', len(groups), 'icons')
assert len(groups) == len(NAMES), merged

for name, g in zip(NAMES, groups):
    ys, xs = np.where(g)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 6
    gm = ndimage.binary_dilation(g, iterations=3)  # giữ viền mềm quanh icon
    sl = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))
    crop = a[sl].copy()
    crop[~gm[sl], 3] = 0
    img = Image.fromarray(crop)
    img.thumbnail((MAX, MAX), Image.LANCZOS)
    img.save(os.path.join(OUT, name + '.png'), optimize=True)
    print('saved', name, img.size)
