# prepare_dataset.py
# GoodReads-Recommendation
# Torin Carmichael
# CSCI 4220

from pathlib import Path
import duckdb # CSV processing
import json
import numpy as np
from scipy.sparse import csr_matrix, save_npz # create sparse matrix for ratings
import pickle # object to byte stream

# Config
BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR.parent / "data" / "raw"
PROCESSED_DIR = BASE_DIR.parent / "data" / "processed"
Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

INTERACTIONS_FILE = RAW_DIR / "goodreads_interactions.csv"
BOOK_MAP_FILE = RAW_DIR / "book_id_map.csv"

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")
con.execute(f"SET temp_directory = '{PROCESSED_DIR / 'duckdb_temp'}'")






"""
------------------
Dataset Statistics
------------------
Analyze dataset to ensure accuracy to UCSD's statistics: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html
Basic Statistics of the Complete Book Graph:

    2,360,655 books (1,521,962 works, 400,390 book series, 829,529 authors)
    876,145 users; 228,648,342 user-book interactions in users' shelves (include 112,131,203 reads and 104,551,549 ratings)
------------------
"""
interactions = str(INTERACTIONS_FILE).replace("\\", "/")
print("Analyzing Goodreads interactions...")

# Count total interactions, unique users, and unique books
stats = con.execute(f"""
    SELECT
        COUNT(*) AS total_interactions,
        COUNT(DISTINCT user_id) AS unique_users,
        COUNT(DISTINCT book_id) AS unique_books,

        COUNT(*) FILTER (
            WHERE TRY_CAST(rating as INTEGER) BETWEEN 1 AND 5
        ) AS actual_ratings,

        COUNT(*) FILTER (
            WHERE TRY_CAST(rating AS INTEGER) = 0
        ) AS unrated_interactions

    FROM read_csv_auto('{interactions}')
""").fetch_df()

print("\nDataset Statistics:")
print(stats.to_string(index=False))
"""
RESULTS:
Dataset Statistics:
 total_interactions  unique_users  unique_books  actual_ratings  unrated_interactions
          228648342        876145       2360650       104551549             124096793
"""







"""
------------------
Clean Interactions
------------------ 
Only retain interactions with a numerical rating. 
The recommendation system will use User-User CF and Pearson Correlation based on numerical rating.
Interations with a missing rating (0) will be discarded.
------------------
"""
book_map = str(BOOK_MAP_FILE).replace("\\", "/")

print("\nLoading rated interactions and mapping book IDs...")

# Count mapped ratings, unique rated users, and unique rated books
con.execute(f"""
    CREATE TEMP TABLE ratings_raw AS

    SELECT
        CAST(i.user_id AS BIGINT) AS user_id,
        CAST(m.book_id AS VARCHAR) AS book_id,
        CAST(i.rating AS INTEGER) AS rating

    FROM read_csv_auto('{interactions}') i

    INNER JOIN read_csv_auto('{book_map}') m
        ON CAST(i.book_id AS BIGINT) =
           CAST(m.book_id_csv AS BIGINT)

    WHERE TRY_CAST(i.rating AS INTEGER) BETWEEN 1 AND 5
""")

print("Mapped ratings:", con.execute("""
    SELECT COUNT(*) FROM ratings_raw
""").fetchone()[0])

print("Unique rated users:", con.execute("""
    SELECT COUNT(DISTINCT user_id) FROM ratings_raw
""").fetchone()[0])

print("Unique rated books:", con.execute("""
    SELECT COUNT(DISTINCT book_id) FROM ratings_raw
""").fetchone()[0])








"""
---------------------------
Dataset Reduction/Filtering
---------------------------
Reducing the dataset based on most active users and most rated books provides the highest overlap with other users.
However, introduces activity bias.
---------------------------
"""
MAX_USERS = 100000
MIN_USER_RATINGS = 10
MIN_BOOK_RATINGS = 10

print("\nFiltering dataset by user and book activity...")

# Select 100,000 most active users
con.execute(f"""
    CREATE TEMP TABLE selected_users AS

    SELECT user_id

    FROM ratings_raw

    GROUP BY user_id

    ORDER BY COUNT(*) DESC

    LIMIT {MAX_USERS}
""")

# Keep rated interactions from selected users
con.execute(f"""
    CREATE TEMP TABLE filtered_ratings AS

    SELECT r.*

    FROM ratings_raw r

    INNER JOIN selected_users u
        ON r.user_id = u.user_id
""")

# Iterative filtering to remove extraneous samples
previous_count = -1
iteration = 0

while True:
    iteration += 1

    # Keep users and books with >= 20 ratings
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE next_ratings AS

        SELECT r.*

        FROM filtered_ratings r

        INNER JOIN (
            SELECT user_id

            FROM filtered_ratings

            GROUP BY user_id

            HAVING COUNT(*) >= {MIN_USER_RATINGS}
        ) u
            ON r.user_id = u.user_id

        INNER JOIN (
            SELECT book_id

            FROM filtered_ratings

            GROUP BY book_id

            HAVING COUNT(*) >= {MIN_BOOK_RATINGS}
        ) b
            ON r.book_id = b.book_id
    """)

    # If the count does not update across an iteration, the filtering is done.
    current_count = con.execute("""
        SELECT COUNT(*) FROM next_ratings
    """).fetchone()[0]

    print(
        f"Iteration {iteration}: "
        f"{current_count:,} ratings remaining"
    )

    con.execute("DROP TABLE filtered_ratings")

    con.execute("""
        ALTER TABLE next_ratings
        RENAME TO filtered_ratings
    """)

    if current_count == previous_count:
        break

    previous_count = current_count

print("\nFiltering complete.")

print("Final users:", con.execute("""
    SELECT COUNT(DISTINCT user_id)
    FROM filtered_ratings
""").fetchone()[0])

print("Final books:", con.execute("""
    SELECT COUNT(DISTINCT book_id)
    FROM filtered_ratings
""").fetchone()[0])

print("Final ratings:", con.execute("""
    SELECT COUNT(*)
    FROM filtered_ratings
""").fetchone()[0])







"""
-------------------
Metadata Processing
-------------------
Math book titles and authors to book ids, for user interaction.
-------------------
"""

BOOKS_FILE = RAW_DIR / "goodreads_books.json.gz"
AUTHORS_FILE = RAW_DIR / "goodreads_book_authors.json.gz"

books_path = str(BOOKS_FILE).replace("\\", "/")
authors_path = str(AUTHORS_FILE).replace("\\", "/")

print("\nLoading book metadata...")

# Grab book title and book author from file
con.execute(f"""
    CREATE TEMP TABLE books_catalog AS

    WITH book_metadata AS (

        SELECT
            CAST(book_id AS VARCHAR) AS book_id,
            title,
            authors

        FROM read_json_auto('{books_path}')

        WHERE CAST(book_id AS VARCHAR) IN (
            SELECT DISTINCT book_id
            FROM filtered_ratings
        )
    ),

    author_metadata AS (

        SELECT
            CAST(author_id AS VARCHAR) AS author_id,
            name

        FROM read_json_auto('{authors_path}')
    ),

    rating_stats AS (

        SELECT
            book_id,
            COUNT(*) AS num_ratings,
            AVG(rating) AS average_rating
        
        FROM filtered_ratings

        GROUP BY book_id
    )

    SELECT
        b.book_id,
        b.title,

        COALESCE(
            STRING_AGG(DISTINCT a.name, ', ' ORDER BY a.name),
            'Unknown'
        ) AS authors,

        rs.num_ratings,
        rs.average_rating

    FROM book_metadata b

    LEFT JOIN UNNEST(b.authors) AS x(author)
        ON TRUE

    LEFT JOIN author_metadata a
        ON CAST(x.author.author_id AS VARCHAR) = a.author_id

    LEFT JOIN rating_stats rs
        ON b.book_id = rs.book_id

    GROUP BY b.book_id, b.title, rs.num_ratings, rs.average_rating
""")

print("Books with metadata:", con.execute("""
    SELECT COUNT(*) FROM books_catalog
""").fetchone()[0])

print("\nSample book records:")

sample = con.execute("""
    SELECT *
    FROM books_catalog
    LIMIT 10
""").fetchdf()

print(sample.to_string(index=False))

"""
---------------------
Export Processed Data
---------------------
"""

ratings_output = PROCESSED_DIR / "ratings.parquet" # used by recommendation algorithm
books_output = PROCESSED_DIR / "books.parquet" # used by user interface application

print("\nExporting processed datasets...")

con.execute(f"""
    COPY (
        SELECT *
        FROM filtered_ratings
    )
    TO '{ratings_output}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute(f"""
    COPY (
        SELECT *
        FROM books_catalog
    )
    TO '{books_output}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

print("Export complete!")


"""
--------------------
Create Sparse Matrix
--------------------
With ~10,000 users and ~526,000 books, the user-book matrix would contain 5.26 trillion cells.
And only 52,308,420 ratings are kept (<1% of the cells would be filled.)
--------------------
"""

print("\nBuilding sparse user-book matrix...")

# Load processed ratings
ratings_df = con.execute("""
    SELECT user_id, book_id, rating
    FROM filtered_ratings
""").fetchdf()

# Create unique ID lists
unique_users = ratings_df["user_id"].unique()
unique_books = ratings_df["book_id"].unique()

# Create mappings
user_to_idx = {
    user_id: idx
    for idx, user_id in enumerate(unique_users)
}

book_to_idx = {
    book_id: idx
    for idx, book_id in enumerate(unique_books)
}

# Convert Goodreads IDs into matrix indices
row_indices = ratings_df["user_id"].map(user_to_idx).to_numpy()

col_indices = ratings_df["book_id"].map(book_to_idx).to_numpy()

ratings = ratings_df["rating"].to_numpy(dtype=np.float32)

# Construct sparse matrix
user_book_matrix = csr_matrix(
    (ratings, (row_indices, col_indices)),
    shape=(len(unique_users), len(unique_books)),
    dtype=np.float32
)

print("\nMatrix created!")
print("Shape:", user_book_matrix.shape)
print("Stored ratings:", user_book_matrix.nnz)
print("Matrix density:", user_book_matrix.nnz / (
    user_book_matrix.shape[0] * user_book_matrix.shape[1]
))

# Save matrix
save_npz(
    PROCESSED_DIR / "user_book_matrix.npz",
    user_book_matrix
)

# Save mappings
with open(PROCESSED_DIR / "user_to_idx.pkl", "wb") as f:
    pickle.dump(user_to_idx, f)

with open(PROCESSED_DIR / "book_to_idx.pkl", "wb") as f:
    pickle.dump(book_to_idx, f)

print("\nSparse matrix and mappings saved.")




"""
---------------------
Verify Matrix Results
---------------------
"""

print("\nValidating matrix...")

print("Users:", len(user_to_idx))
print("Books:", len(book_to_idx))

print("Matrix dimensions:", user_book_matrix.shape)

print("Nonzero values:", user_book_matrix.nnz)

print("First user's ratings:")

first_user = user_book_matrix[0]

rated_books = first_user.indices
rated_values = first_user.data

for book_idx, rating in zip(rated_books[:10], rated_values[:10]):
    print(book_idx, rating)