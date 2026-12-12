from pathlib import Path
import pandas as pd
import numpy as np

from .similarity import UserSimilarity
from recommender.recommender import Recommender


DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
)

# Initialize engine
engine = UserSimilarity(DATA_DIR)

# Load book catalog
books = pd.read_parquet(
    DATA_DIR / "books.parquet"
)

# Select 5 books from the catalog
popular_books = (
    engine.matrix.getnnz(axis=0)
)

popular_indices = np.argsort(popular_books)[-5:][::-1]

sample_books = books[
    books["book_id"].isin([
        engine.idx_to_book[idx]
        for idx in popular_indices
    ])
]

# Create a temporary user profile
user_ratings = {
    str(book_id): rating
    for book_id, rating in zip(
        sample_books["book_id"],
        [5, 4, 5, 3, 4]
    )
}

print("\nChecking submitted books:")

for book_id in user_ratings:

    book_idx = engine.book_to_idx[book_id]

    users = engine.matrix[:, book_idx].nnz

    print(
        f"Book {book_id}: "
        f"{users} existing ratings"
    )

candidates = engine.find_candidates(user_ratings)

print("\nCandidate users:", len(candidates))

print("\nSubmitted ratings:")
print(user_ratings)

# Find similar users
similar_users = engine.find_similar_users(
    user_ratings,
    top_n=10
)

print("\nSimilar users:")

for user_idx, similarity in similar_users:

    user_id = engine.idx_to_user[user_idx]

    print(
        f"User: {user_id} | "
        f"Pearson: {similarity:.4f}"
    )


recommender = Recommender(engine, DATA_DIR)
recommendations = recommender.recommend(user_ratings)

display_columns = [
    "title",
    "authors",
    "predicted_rating",
    "num_users"
]

print(
    recommendations[display_columns].to_string(
        index=False,
        formatters={
            "predicted_rating": "{:.2f}".format
        }
    )
)

print(recommendations["num_users"].value_counts().sort_index())


top_books = books.nlargest(10, "num_ratings")

print(
    top_books[
        ["title", "authors", "num_ratings", "average_rating"]
    ].to_string(index=False)
)