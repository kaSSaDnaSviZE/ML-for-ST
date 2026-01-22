from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityChecker:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            stop_words=None,   # <-- важно: в sklearn нет "russian"
            min_df=1
        )

    def check(self, new_text: str, old_texts: list[str]) -> float:
        if not old_texts:
            return 0.0

        all_texts = old_texts + [new_text]
        tfidf = self.vectorizer.fit_transform(all_texts)

        new_vec = tfidf[-1]
        old_vecs = tfidf[:-1]

        scores = cosine_similarity(new_vec, old_vecs)
        return float(scores.max())
