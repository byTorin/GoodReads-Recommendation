# similarity.py
# GoodReads-Recommendation
# Torin Carmichael
# CSCI 4220

from pathlib import Path
import pickle # load pickled byte streams
import numpy as np
from scipy.sparse import load_npz # load sparse matrix

class UserSimilarity:

    def __init__(self, data_dir, min_common_books=3):
        self.data_dir = Path(data_dir)
        self.min_common_books = min_common_books

        # load matrix
        self.matrix = load_npz(
            self.data_dir / "user_book_matrix.npz"
        ).tocsr()

        # load mappings
        with open(
            self.data_dir / "user_to_idx.pkl", "rb"
        ) as f:
            self.user_to_idx = pickle.load(f)

        with open(
            self.data_dir / "book_to_idx.pkl", "rb"
        ) as f:
            self.book_to_idx = pickle.load(f)

        # reverse mapping
        self.idx_to_user = {
            idx: user_id
            for user_id, idx in self.user_to_idx.items()
        }

        self.idx_to_book = {
            idx: book_id
            for book_id, idx in self.book_to_idx.items()
        }

        #print("Similarity engine initialized.")
        #print("Users:", self.matrix.shape[0])
        #print("Books:", self.matrix.shape[1])

    def find_candidates(self, user_ratings):

        candidate_counts = {}

        for book_id in user_ratings:
            if book_id not in self.book_to_idx:
                continue
            book_idx = self.book_to_idx[book_id]

            # collect users who have rated this book
            users = self.matrix[:, book_idx].tocoo().row
            for user_idx in users:
                candidate_counts[user_idx] = (candidate_counts.get(user_idx,0) + 1)

        # keep candidates with overlap greater or equal to min_common_books
        candidates = [
            user_idx for user_idx, count in candidate_counts.items()
            if count >= self.min_common_books
        ]

        return candidates

    def pearson_similarity(self, user_ratings, user_idx):
        shared_books = []
        user_values = []
        existing_values = []

        # find book_idxs that current user and existing user have both rated
        for book_id, rating in user_ratings.items():
            if book_id not in self.book_to_idx:
                continue
            book_idx = self.book_to_idx[book_id]
            existing_rating = self.matrix[user_idx, book_idx]
            if existing_rating != 0:
                shared_books.append(book_idx)
                user_values.append(rating)
                existing_values.append(float(existing_rating))

        # Ensure overlap
        if len(shared_books) < self.min_common_books:
            return None

        user_values = np.asarray(user_values, dtype=np.float64)
        existing_values = np.asarray(existing_values, dtype=np.float64)

        # Calculate Pearson correlation
        user_centered = user_values - user_values.mean()
        existing_centered = (existing_values - existing_values.mean())
        
        numerator = np.dot(user_centered, existing_centered)
        denominator = (
            np.sqrt(np.dot(user_centered, user_centered))
            *
            np.sqrt(np.dot(existing_centered, existing_centered))
        )

        # Correlation is undefined for constant ratings
        if denominator == 0:
            return None

        return float(numerator / denominator)

    def find_similar_users(self, user_ratings, top_n=50):
        candidates = self.find_candidates(user_ratings)

        similarities = []

        # add all users with similarity > 0
        for user_idx in candidates:
            similarity = self.pearson_similarity(user_ratings, user_idx)
            if similarity is not None and similarity > 0:
                similarities.append((user_idx, similarity))

        # sort and return top n (50) similar users
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_n]