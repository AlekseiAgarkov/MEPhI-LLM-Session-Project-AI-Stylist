import os
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = os.getenv("IMAGE_CACHE_DIR")
os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_LIMIT = int(os.getenv("IMAGE_CACHE_LIMIT"))


def init_catalog(data_p: Path):
    catalog_df = pd.read_csv(data_p / "catalog.csv")
    catalog_df['product_id'] = catalog_df['product_id'].apply(int)

    catalog_index = {pid: i for i, pid in enumerate(catalog_df['product_id'])}
    catalog_tokens = {pid: set(doc.split())
                      for pid, doc in zip(catalog_df['product_id'], catalog_df['doc_lemma'])}

    return catalog_df, catalog_index, catalog_tokens


def init_cache_order(cache_dir=None):
    cache_order = OrderedDict()
    files = [(f, os.path.getmtime(os.path.join(cache_dir or CACHE_DIR, f)))
             for f in os.listdir(cache_dir or CACHE_DIR)]
    for f, _ in sorted(files, key=lambda x: x[1]):
        cache_order[f] = None

    return cache_order


def load_css(assets_path: Path):
    with open(assets_path / "gallery_style.css", "r") as f:
        gallery_css = f.read()
    return gallery_css
