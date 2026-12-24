from pathlib import Path

import pandas as pd
from PIL import Image

from src.app.images import load_image_fit

BLANK = Image.new('RGB', (256, 256), (255, 255, 255))


def init_catalog(data_p: Path):
    catalog_df = pd.read_csv(data_p / "catalog.csv")
    catalog_df['product_id'] = catalog_df['product_id'].apply(int)

    catalog_index = {pid: i for i, pid in enumerate(catalog_df['product_id'])}
    catalog_tokens = {pid: set(doc.split())
                      for pid, doc in zip(catalog_df['product_id'], catalog_df['doc_lemma'])}

    return catalog_df, catalog_index, catalog_tokens


def _shrink(img, size=200):
    if not isinstance(img, Image.Image):
        return img
    img = img.copy()
    img.thumbnail((size, size))
    return img


def build_gallery_rows(logger, top_df, bottom_df, shoes_df):
    rows = []
    for i in range(3):
        for name, df in (("top", top_df), ("bottom", bottom_df), ("shoes", shoes_df)):
            logger.info(f"constructing {name}")
            if i < len(df):
                row = df.iloc[i]
                img = load_image_fit(row['first_photo_url']) or BLANK
                # img = _shrink(img, 200)
                caption = f"{row['product_id']}: {row['title']}\n{int(row['price']):,}₽".replace(',', ' ')
                rows.append((img, caption))
            else:
                rows.append((BLANK, ""))
    return rows
