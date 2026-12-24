import ast
from pathlib import Path

import kagglehub
import pandas as pd
from tqdm.auto import tqdm

from src.preprocessing.lemmatization import Lemmatizer
from src.preprocessing.text import clean_text, build_doc

if __name__ == '__main__':
    path = kagglehub.competition_download('mephi-nlp-ir-task')
    path = Path(path)

    train_df = pd.read_csv(path / "train.csv")
    train_df['relevant_ids'] = (train_df['relevant_ids']
                                .str.split(" ")
                                .apply(lambda x: [int(_) for _ in x]))

    catalog_df = pd.read_csv(path / "catalog.csv")
    catalog_df['product_id'] = catalog_df['product_id'].apply(int)
    cat_list_cols = ['color', 'length', 'material']
    for c in cat_list_cols:
        catalog_df[c] = catalog_df[c].apply(ast.literal_eval)

    lemmatizer = Lemmatizer()

    tqdm.pandas()

    train_df['query_clean'] = train_df['query'].progress_map(clean_text)

    catalog_df['description'] = catalog_df['description'].fillna("")
    catalog_df['category'] = catalog_df['category'].fillna("")
    catalog_df['doc'] = catalog_df.apply(build_doc, axis=1)

    train_df['query_lemma'] = lemmatizer.lemmatize(train_df['query'])
    catalog_df['doc_lemma'] = lemmatizer.lemmatize(catalog_df['doc'])

    catalog_cols = [
        "product_id",
        "title",
        "shop_name",
        "price",
        "doc_lemma",
        "first_photo_url",
    ]
    catalog_df[catalog_cols].to_csv("data/catalog.csv", index=False)
    train_df[["id", "query", "query_lemma", "relevant_ids"]].to_csv("data/train.csv", index=False)
