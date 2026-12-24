import hashlib
import os
import traceback
from collections import OrderedDict
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = os.getenv("IMAGE_CACHE_DIR")
CACHE_LIMIT = int(os.getenv("IMAGE_CACHE_LIMIT"))
os.makedirs(CACHE_DIR, exist_ok=True)

_cache_order = OrderedDict()


def init_cache_order():
    files = [(f, os.path.getmtime(os.path.join(CACHE_DIR, f))) for f in os.listdir(CACHE_DIR)]
    for f, _ in sorted(files, key=lambda x: x[1]):
        _cache_order[f] = None


def _cache_name(url):
    return hashlib.md5(url.encode()).hexdigest() + '.img'


def _evict_if_needed():
    while len(_cache_order) > CACHE_LIMIT:
        old, _ = _cache_order.popitem(last=False)
        p = os.path.join(CACHE_DIR, old)
        if os.path.exists(p):
            os.remove(p)


def load_image(url, size=(256, 256)):
    name = _cache_name(url)
    path = os.path.join(CACHE_DIR, name)
    if not os.path.exists(path):
        if not image_loads(url):
            return None
    try:
        img = Image.open(path).convert('RGB')
        return img.resize(size)
    except Exception:
        return None


def load_image_fit(url, size=(256, 256), bg=(255, 255, 255)):
    img = load_image(url, size=size)
    if img is None:
        return None
    img.thumbnail(size)
    canvas = Image.new('RGB', size, bg)
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return canvas


def image_loads(url):
    if not isinstance(url, str) or not url:
        return False
    name = _cache_name(url)
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        try:
            _cache_order.move_to_end(name)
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
        _cache_order[name] = None
        _evict_if_needed()
        return True
    except Exception:
        return False


def show_three(df, size=(256, 256)):
    fig, axes = plt.subplots(1, 3, figsize=(9, 4))
    for ax, (_, row) in zip(axes, df.iterrows()):
        img = load_image_fit(row['first_photo_url'], size=size)
        if img is None:
            ax.imshow(np.ones((size[1], size[0], 3), dtype=np.uint8) * 255)
        else:
            ax.imshow(img)
        ax.axis('off')
        ax.set_title(f"{row['title']}\n{int(row['price']):,}₽".replace(',', ' '),
                     fontsize=9,
                     ha='center')
    plt.tight_layout()
    plt.show()
