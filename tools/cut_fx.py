"""Cắt nền hồ, vết bẩn và tiền rơi.
  assets/background/image.png -> assets/bg/tank.jpg  (1280x720)
  assets/vet-ban/image.png    -> assets/fx/dirt_*.png
  assets/drop-coins/image.png -> assets/fx/coin_*.png
Chạy: python tools/cut_fx.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = lambda *p: os.path.join(ROOT, 'assets', *p)
os.makedirs(A('bg'), exist_ok=True)
os.makedirs(A('fx'), exist_ok=True)

# ---------- nền: phủ kín 1280x720, giữ trọn bức tượng ở phía trên ----------
bg = Image.open(A('background', 'image.png')).convert('RGB')
W, H = 1280, 720
s = W / bg.width
crop_h = round(H / s)
top = 60                                   # bỏ 60px trên cùng (chỉ là nước tối)
bg.crop((0, top, bg.width, top + crop_h)).resize((W, H), Image.LANCZOS).save(A('bg', 'tank.jpg'), quality=88)
print('bg', W, H, 'top', top, 'crop_h', crop_h)


def pieces(path, names, maxsize):
    """names: {tên: (x0, y0, x1, y1)} khung gần đúng trên ảnh gốc"""
    a = np.array(Image.open(path).convert('RGBA'))
    al = a[..., 3]
    m = al > 40
    lab, n = nd.label(m)
    sz = nd.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, [i + 1 for i, v in enumerate(sz) if v >= 40])
    grp, _ = nd.label(nd.binary_dilation(m, iterations=10))
    for name, (x0, y0, x1, y1) in names.items():
        own = np.bincount(grp[y0:y1, x0:x1].ravel(), minlength=grp.max() + 1)
        own[0] = 0
        gid = int(own.argmax())
        pad = 40
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(a.shape[1], x1 + pad), min(a.shape[0], y1 + pad)
        crop = a[Y0:Y1, X0:X1].copy()
        g = grp[Y0:Y1, X0:X1]
        crop[(g != 0) & (g != gid), 3] = 0          # bỏ phần của mảng khác
        crop[crop[..., 3] < 12, 3] = 0              # bỏ nhiễu rất mờ
        ys, xs = np.where(crop[..., 3] > 0)
        crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        img = Image.fromarray(crop)
        img.thumbnail((maxsize, maxsize), Image.LANCZOS)
        img.save(A('fx', name + '.png'), optimize=True)
        print(name, img.size)


pieces(A('vet-ban', 'image.png'), {
    'dirt_moss1': (199, 492, 500, 786), 'dirt_moss2': (235, 777, 526, 1049),
    'dirt_moss3': (1486, 746, 1775, 1017), 'dirt_moss4': (251, 1294, 664, 1600),
    'dirt_splat1': (1905, 398, 2066, 546), 'dirt_splat2': (1113, 987, 1330, 1206),
    'dirt_splat3': (1721, 1290, 2011, 1571), 'dirt_splat4': (1314, 1377, 1503, 1558),
    'dirt_puddle': (851, 1400, 1109, 1536),
    'dirt_bubble1': (584, 489, 745, 652), 'dirt_bubble2': (811, 491, 964, 647),
}, 220)

pieces(A('drop-coins', 'image.png'), {
    'coin_1': (786, 776, 1000, 974),      # 1 đồng trong bong bóng
    'coin_3': (1518, 421, 1718, 524),     # 3 đồng
    'coin_5': (399, 422, 625, 544),       # chùm nhiều đồng
}, 128)
