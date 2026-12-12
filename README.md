# **Introduction**

This is a Book Recommendation system, based on a Goodreads dataset.

# **Dataset**

Dataset can be found here: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

For this project, I was purely interesting in user-book interactions with non-zero numerical ratings.

Mengting Wan, Julian McAuley, "Item Recommendation on Monotonic Behavior Chains", in RecSys'18. [bibtex]
Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley, "Fine-Grained Spoiler Detection from Large-Scale Review Corpora", in ACL'19. [bibtex]

# **Implementation**

**prepare_dataset.py**
  The dataset was preprocessed by removing zero-rating interactions, reducing the size of the dataset down to 100,000 users and books with >= 10 ratings
  A sparse matrix is created to store the filtered user-book interactions.

**similarity.py**
  Creates UserSimilarity class, which defines the Pearson Correlation function.

**recommender.py**
  Creates Recommender class, using UserSimilarity to generate recommendations based on the user's ratings and similar existing user's ratings.

**app.py**
  Main executable, contains functions:
    Add to Reading List,
    View Reading List,
    Generate Recommendations,
    Get book metadata

# **Results**
  There are books in the dataset which need to be filtered out or combined.
  The Recommender suffers from a dataset without much overlap. Larger dataset would be helpful.
  The only results I can replicate thus far are rating a small number of the most popular books.
