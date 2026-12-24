import numpy as np
import pandas as pd
import rank_bm25
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ltr.ranking import get_candidates
from src.preprocessing.lemmatization import lemmatize
from src.preprocessing.text import clean_text


def search(query,
           ltr_model,
           nlp,
           corpus_bm25: rank_bm25.BM25Okapi,
           tfidf_vectorizer: TfidfVectorizer,
           corpus_tfidf,
           corpus_df: pd.DataFrame,
           catalog_index: dict,
           catalog_tokens: dict,
           id_col: str = 'product_id',
           k=18):
    q_clean = clean_text(query)
    q_lemma = lemmatize(q_clean, nlp)
    feature_cols = ['bm25',
                    'tfidf_cos',
                    'len_ratio',
                    'exact_match']

    cands = get_candidates(query=q_lemma,
                           corpus_bm25=corpus_bm25,
                           tfidf_vectorizer=tfidf_vectorizer,
                           corpus_tfidf=corpus_tfidf,
                           corpus_df=corpus_df,
                           id_col=id_col,
                           k=k)

    q_tokens = set(q_lemma.split())
    qn = max(len(q_tokens), 1)
    q_vec = tfidf_vectorizer.transform([q_lemma])

    pos = [catalog_index[pid] for pid in cands]
    feats = []
    for pid, p in zip(cands, pos):
        d_tokens = catalog_tokens[pid]
        feats.append({
            'bm25': float(corpus_bm25.get_scores(q_lemma.split())[p]),
            'tfidf_cos': float(cosine_similarity(q_vec, corpus_tfidf[p]).ravel()[0]),
            'len_ratio': len(q_tokens) / max(len(d_tokens), 1),
            'exact_match': len(q_tokens & d_tokens) / qn,
        })

    X = np.array([[f[c] for c in feature_cols] for f in feats])
    scores = ltr_model.predict(X, num_iteration=ltr_model.best_iteration)
    order = np.argsort(scores)[::-1][:k]
    return [cands[i] for i in order]
