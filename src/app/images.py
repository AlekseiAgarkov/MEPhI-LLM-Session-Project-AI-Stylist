import hashlib
import os
import traceback
from io import BytesIO

import requests
from PIL import Image

from app.initialization import CACHE_DIR, CACHE_LIMIT

BLANK = Image.new('RGB', (256, 256), (255, 255, 255))


def _cache_name(url):
    return hashlib.md5(url.encode()).hexdigest() + '.img'


def _evict_if_needed(cache_order):
    while len(cache_order) > CACHE_LIMIT:
        old, _ = cache_order.popitem(last=False)
        p = os.path.join(CACHE_DIR, old)
        if os.path.exists(p):
            os.remove(p)


def load_image(url, cache_order, size=(256, 256)):
    name = _cache_name(url)
    path = os.path.join(CACHE_DIR, name)
    if not os.path.exists(path):
        if not image_loads(url, cache_order):
            return None
    try:
        img = Image.open(path).convert('RGB')
        return img.resize(size)
    except Exception:
        return None


def load_image_fit(url, cache_order, size=(256, 256), bg=(255, 255, 255)):
    img = load_image(url, cache_order=cache_order, size=size)
    if img is None:
        return None
    img.thumbnail(size)
    canvas = Image.new('RGB', size, bg)
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return canvas


def image_loads(url, cache_order):
    if not isinstance(url, str) or not url:
        return False
    name = _cache_name(url)
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        if name not in cache_order.keys():
            cache_order[name] = None
        try:
            cache_order.move_to_end(name)
        except Exception:
            traceback.print_exc()
        return True
    try:
        r = requests.get(url, timeout=5)
        if r.status_code != 200:
            return False
        Image.open(BytesIO(r.content)).verify()
        with open(path, 'wb') as f:
            f.write(r.content)
        cache_order[name] = None
        _evict_if_needed(cache_order)
        return True
    except Exception:
        return False


def build_gallery_rows(top_df, bottom_df, shoes_df, cache_order):
    rows = []
    for i in range(3):
        for name, df in (("top", top_df), ("bottom", bottom_df), ("shoes", shoes_df)):
            if i < len(df):
                row = df.iloc[i]
                img = load_image_fit(row['first_photo_url'], cache_order=cache_order) or BLANK
                caption = f"{row['product_id']}: {row['title']}\n{int(row['price']):,}₽".replace(',', ' ')
                rows.append((img, caption))
            else:
                rows.append((BLANK, ""))
    return rows
