"""Cắt sprite cá từ assets/images thành từng file PNG nền trong suốt trong assets/fish/.
Chạy: python tools/cut_sprites.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'assets', 'images')
OUT = os.path.join(ROOT, 'assets', 'fish')
MAX_W = 320
os.makedirs(OUT, exist_ok=True)

SHEETS = {
    'image_1.png': [['onglao', 'meo', 'muikim', 'nocsung', 'bosua'],
                    ['mattrang', 'thantiendo', 'phuonglua', 'huongduong', 'danchoi']],
    'image_2.png': [['noctim', 'he', 'thienthan', 'hongdo', 'buom'],
                    ['baymau', 'mapcon', 'xiem', 'uyenuong', 'tre']],
}


def save(img, name):
    w, h = img.size
    if w > MAX_W:
        img = img.resize((MAX_W, round(h * MAX_W / w)), Image.LANCZOS)
    img.save(os.path.join(OUT, name + '.png'), optimize=True)
    print('saved', name, img.size)


def starter():
    im = Image.open(os.path.join(SRC, 'image.png')).convert('RGBA')
    a = np.array(im)
    alpha = a[:, :, 3]
    lab, n = ndimage.label(alpha > 128)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    biggest = int(np.argmax(sizes)) + 1
    keep = ndimage.binary_dilation(lab == biggest, iterations=6)
    a[~keep] = 0
    ys, xs = np.where(a[:, :, 3] > 10)
    pad = 6
    crop = Image.fromarray(a).crop((xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad))
    save(crop, 'cam')


# Loài có lòng trắng mắt hở ra ngoài viền: cần nối nét mạnh hơn
STRONG_CLOSE = {'he', 'mapcon'}


def make_mask(a, dist, close_iter):
    # điểm chắc chắn thuộc cá = khác trắng rõ rệt; nối các nét viền rồi lấp kín bên trong
    core = dist > 35
    core = ndimage.binary_opening(core, iterations=1)
    core = ndimage.binary_closing(core, iterations=close_iter)
    fg = ndimage.binary_fill_holes(core)
    # bỏ các đốm nhỏ / vệt mờ của nền
    lab0, n0 = ndimage.label(fg)
    if n0:
        sizes = ndimage.sum(fg, lab0, range(1, n0 + 1))
        fg = np.isin(lab0, [i + 1 for i, s in enumerate(sizes) if s >= 400])
    fg = ndimage.binary_erosion(fg, iterations=1)
    # viền mềm
    alpha = np.where(fg, 255, 0).astype(np.float32)
    edge = fg & ~ndimage.binary_erosion(fg, iterations=2)
    alpha[edge] = np.clip(dist[edge] * 6, 60, 255)
    return fg, np.dstack([a.astype(np.uint8), alpha.astype(np.uint8)])


def sheet(fname, names):
    im = Image.open(os.path.join(SRC, fname)).convert('RGB')
    a = np.array(im).astype(np.int16)
    H, W = a.shape[:2]
    dist = np.abs(255 - a).max(axis=2)
    fg, rgba = make_mask(a, dist, 6)
    _, rgba_strong = make_mask(a, dist, 11)

    comp, n = ndimage.label(fg)
    objs = ndimage.find_objects(comp)
    rows, cols = len(names), len(names[0])
    boxes = {}
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        if (comp[sl] == i + 1).sum() < 400:
            continue
        cy = (sl[0].start + sl[0].stop) / 2
        cx = (sl[1].start + sl[1].stop) / 2
        r = min(rows - 1, int(cy / (H / rows)))
        c = min(cols - 1, int(cx / (W / cols)))
        b = boxes.get((r, c))
        box = [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop]
        boxes[(r, c)] = box if b is None else [min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3])]
    for (r, c), (x0, y0, x1, y1) in boxes.items():
        name = names[r][c]
        src = rgba_strong if name in STRONG_CLOSE else rgba
        pad = 8
        save(Image.fromarray(src).crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad)), name)


if __name__ == '__main__':
    starter()
    for f, names in SHEETS.items():
        sheet(f, names)
