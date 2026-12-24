import pandas as pd
import spacy


class Lemmatizer:
    def __init__(self):
        self.nlp = spacy.load('ru_core_news_sm')

    def lemmatize(self, series: pd.Series):
        return series.progress_map(self._lemmatize)

    def _lemmatize(self, s):
        return ' '.join(t.lemma_ for t in self.nlp(s) if not t.is_stop and t.is_alpha)
