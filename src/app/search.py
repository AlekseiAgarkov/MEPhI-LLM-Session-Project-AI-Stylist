from collections import OrderedDict
from typing import Optional

import numpy as np
import pandas as pd
import rank_bm25
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.app.images import image_loads, _cache_name
from src.ltr.ranking import get_candidates, rank_by_bm25
from src.preprocessing.lemmatization import lemmatize
from src.preprocessing.text import clean_text


class Searcher:
    def __init__(self,
                 model,
                 nlp,
                 corpus_bm25: rank_bm25.BM25Okapi,
                 tfidf_vectorizer: TfidfVectorizer,
                 corpus_tfidf,
                 corpus_df: pd.DataFrame,
                 catalog_index: dict,
                 catalog_tokens: dict,
                 cache_order: Optional[OrderedDict] = None,
                 id_col: str = 'product_id',
                 candidate_pool_k: int = 100,
                 k: int = 18):
        self._ltr_model = model
        self._nlp = nlp
        self._corpus_bm25 = corpus_bm25
        self._tfidf_vectorizer = tfidf_vectorizer
        self._corpus_tfidf = corpus_tfidf
        self._corpus_df = corpus_df
        self._catalog_index = catalog_index
        self._catalog_tokens = catalog_tokens
        self._id_col = id_col
        self._candidate_pool_k = candidate_pool_k
        self._k = k
        self._cache_order = cache_order or OrderedDict()

    def _search(self, query):
        q_clean = clean_text(query)
        q_lemma = lemmatize(q_clean, self._nlp)
        feature_cols = ['bm25',
                        'tfidf_cos',
                        'len_ratio',
                        'exact_match']

        cands = get_candidates(query=q_lemma,
                               corpus_bm25=self._corpus_bm25,
                               tfidf_vectorizer=self._tfidf_vectorizer,
                               corpus_tfidf=self._corpus_tfidf,
                               corpus_df=self._corpus_df,
                               id_col=self._id_col,
                               k=self._candidate_pool_k)

        q_tokens = set(q_lemma.split())
        qn = max(len(q_tokens), 1)
        q_vec = self._tfidf_vectorizer.transform([q_lemma])

        pos = [self._catalog_index[pid] for pid in cands]
        feats = []
        for pid, p in zip(cands, pos):
            d_tokens = self._catalog_tokens[pid]
            feats.append({
                'bm25': float(self._corpus_bm25.get_scores(q_lemma.split())[p]),
                'tfidf_cos': float(cosine_similarity(q_vec, self._corpus_tfidf[p]).ravel()[0]),
                'len_ratio': len(q_tokens) / max(len(d_tokens), 1),
                'exact_match': len(q_tokens & d_tokens) / qn,
            })

        X = np.array([[f[c] for c in feature_cols] for f in feats])
        scores = self._ltr_model.predict(X)
        order = np.argsort(scores)[::-1][:self._k]
        return [cands[i] for i in order]

    def build_catalog_examples(self, customer_input, examples=5):
        idx = rank_by_bm25(query=customer_input, corpus_bm25=self._corpus_bm25, k=examples)
        titles = self._corpus_df[self._id_col].iloc[idx].tolist()
        return "\n".join(f"- {t}" for t in titles)

    def pick_three(self, query):
        ids = list(map(int, self._search(query)))
        df = self._corpus_df.loc[
            self._corpus_df['product_id'].isin(ids),
            ['product_id', 'title', 'shop_name', 'price', 'first_photo_url']
        ].copy()
        df['__order'] = df['product_id'].map({pid: i for i, pid in enumerate(ids)})
        df = df.sort_values('__order').drop(columns='__order').reset_index(drop=True)
        df = df.sort_values('price', ascending=False).reset_index(drop=True)

        n = len(df)
        parts = [df.iloc[i * n // 3:(i + 1) * n // 3] for i in range(3)]

        picked = []
        used_brands = set()
        for part in parts:
            cand = part[~part['shop_name'].isin(used_brands)]
            for _, row in cand.iterrows():
                if image_loads(row['first_photo_url'], cache_order=self._cache_order):
                    picked.append(row)
                    used_brands.add(row['shop_name'])
                    break

        return pd.DataFrame(picked).reset_index(drop=True)
