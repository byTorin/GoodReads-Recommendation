# recommender.py
# GoodReads-Recommendation
# Torin Carmichael
# CSCI 4220

from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict

from .similarity import UserSimilarity

class Recommender:

    def __init__(self, similarity_engine, data_dir):
        self.engine = similarity_engine
        self.books = pd.read_parquet(data_dir/"books.parquet")
        self.books["book_id"] = self.books["book_id"].astype(str)

    def recommend(self, user_ratings, top_n=10):

        min_support = 3

        scores = defaultdict(float)
        similarity_totals = defaultdict(float)
        user_counts = defaultdict(int)

        similar_users = self.engine.find_similar_users(user_ratings, top_n=50)
        rated_books = set(user_ratings.keys())

        for user_idx, similarity in similar_users:

            user_row = self.engine.matrix[user_idx]
            book_indices = user_row.indices
            ratings = user_row.data

            for book_idx, rating in zip(book_indices, ratings):
                book_id = self.engine.idx_to_book[book_idx]
                if book_id in rated_books:
                    continue
                scores[book_idx] += similarity * rating
                similarity_totals[book_idx] += similarity
                user_counts[book_idx] += 1

        recommendation_scores = {
            book_idx: scores[book_idx] / similarity_totals[book_idx] 
            for book_idx in scores
            if user_counts[book_idx] >= min_support
        }

        print("Candidates before filtering:", len(scores))
        print("Candidates after filtering:", len(recommendation_scores))

        top_books = sorted(
            recommendation_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        top_book_ids = [
            (self.engine.idx_to_book[book_idx], score, user_counts[book_idx])
            for book_idx, score in top_books
        ]

        recommendations = pd.DataFrame(
            top_book_ids,
            columns=["book_id", "predicted_rating", "num_users"]
        )

        recommendations = recommendations.merge(
            self.books,
            on="book_id",
            how="left"
        )

        return recommendations