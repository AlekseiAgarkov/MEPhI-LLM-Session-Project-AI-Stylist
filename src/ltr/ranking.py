import pandas as pd
import rank_bm25
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def fit_bm25(corpus_df: pd.DataFrame, col: str = 'doc_lemma') -> rank_bm25.BM25Okapi:
    return rank_bm25.BM25Okapi([d.split() for d in corpus_df[col]])


def fit_tfidf(corpus_df: pd.DataFrame, col: str = 'doc_lemma', ngram_range=(1, 3), min_df=2, max_features=200000):
    tfidf = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_features=max_features)
    tfidf.fit(corpus_df[col])
    return tfidf


def rank_by_bm25(query: str, corpus_bm25: rank_bm25.BM25Okapi, k=10):
    return (corpus_bm25.get_scores(query.split())
            .argsort()[::-1][:k])


def rank_by_tfidf(query, tfidf_vectorizer: TfidfVectorizer, corpus_tfidf, k=10):
    return (cosine_similarity(tfidf_vectorizer.transform([query]), corpus_tfidf)
            .ravel()
            .argsort()[::-1][:k])


def get_candidates(query,
                   corpus_bm25: rank_bm25.BM25Okapi,
                   tfidf_vectorizer: TfidfVectorizer,
                   corpus_tfidf,
                   corpus_df: pd.DataFrame,
                   id_col: str = 'product_id',
                   k=10):
    bm25_idx = rank_by_bm25(query=query, corpus_bm25=corpus_bm25, k=k)
    tfidf_idx = rank_by_tfidf(query=query, tfidf_vectorizer=tfidf_vectorizer, corpus_tfidf=corpus_tfidf, k=k)
    bm25_cand = corpus_df[id_col].iloc[bm25_idx].tolist()
    tfidf_cand = corpus_df[id_col].iloc[tfidf_idx].tolist()
    cand = set()
    cand.update(bm25_cand)
    cand.update(tfidf_cand)
    return list(cand)
