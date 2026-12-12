# app.py
# GoodReads-Recommendation
# Torin Carmichael
# CSCI 4220

from pathlib import Path
import pandas as pd
import os
import sys
import termios
import tty
import json

from recommender.similarity import UserSimilarity
from recommender.recommender import Recommender

"""
----------
Initialize 
----------
"""

DATA_DIR = Path(__file__).resolve().parent / "data" / "processed"

engine = UserSimilarity(DATA_DIR)
recommender = Recommender(engine, DATA_DIR)

books = recommender.books
books["book_id"] = books["book_id"].astype(str)

user_ratings = {}





"""
------------
Search Books 
------------
"""
def search_books(query):
    matches = books[
        books["title"].str.contains(query, case=False, na=False, regex=False)
    ]

    matches = matches.sort_values(
        by="num_ratings",
        ascending=False
    )

    return matches.head(10)






"""
-------------------
Print Book Metadata 
-------------------
"""
def get_book_metadata():

    while True:
            query = input("\nSearch for a book (or 'Exit'): ").strip()
    
            if query.lower() == "exit":
                break
    
            if not query:
                continue
    
            matches = search_books(query)
    
            if matches.empty:
                print("No matching books found.")
                continue
    
            print("\nMatching books:")
    
            for i, (_, book) in enumerate(matches.iterrows(), start=1):
                print(f"{i}) {book['title']} - {book['authors']}")
    
            choice = input("\nSelect number (or 0 to cancel): ")
    
            try:
                choice = int(choice)
    
                if choice == 0:
                    continue
    
                if choice < 1 or choice > len(matches):
                    print("Invalid selection.")
                    continue
    
            except ValueError:
                print("Please enter a valid number.")
                continue
    
            selected_book = matches.iloc[choice - 1]
            book_id = selected_book["book_id"]

            book = books[books["book_id"] == book_id].iloc[0]

            print(
                f"{book['title']} - {book['authors']} "
                f"- Ratings: {book['num_ratings']} "
                f"- Average: {book['average_rating']:.2f}/5"
            )

            if book_id in user_ratings:
                print(f"You've already added this book with your rating: {user_ratings[book_id]}/5")
                continue
    




"""
-------------------------
Add Books to Reading List 
-------------------------
""" 
def add_books():

    while True:
        query = input("\nSearch for a book (or 'Exit'): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        matches = search_books(query)

        if matches.empty:
            print("No matching books found.")
            continue

        print("\nMatching books:")

        for i, (_, book) in enumerate(matches.iterrows(), start=1):
            print(f"{i}) {book['title']} - {book['authors']}")

        choice = input("\nSelect number (or 0 to cancel): ")

        try:
            choice = int(choice)

            if choice == 0:
                continue

            if choice < 1 or choice > len(matches):
                print("Invalid selection.")
                continue

        except ValueError:
            print("Please enter a valid number.")
            continue

        selected_book = matches.iloc[choice - 1]
        book_id = selected_book["book_id"]

        if book_id in user_ratings:
            print("You've already added this book.")
            continue

        try:
            rating = int(input("Rate this book (1-5): "))

            if rating < 1 or rating > 5:
                print("Rating must be between 1 and 5.")
                continue

        except ValueError:
            print("Please enter a number.")
            continue

        user_ratings[book_id] = rating

        print(f"Added: {selected_book['title']} ({rating}/5)")






"""
--------------------
Display Reading List 
--------------------
"""

def show_reading_list():
    print("\nYour reading list: ")
    if not user_ratings:
        print("No books added yet.")
        return

    for i, (book_id, rating) in enumerate(user_ratings.items(),start=1):
        book = books[books["book_id"] == book_id].iloc[0]
        print(f"{i}) {book['title']} - {book['authors']} - {rating}/5")



"""
------------------------
Generate Recommendations 
------------------------
"""
def generate_recommendations():

    if len(user_ratings) < 1:
        print("\nPlease add at least one books first.")
        return

    recommendations = recommender.recommend(
        user_ratings,
        top_n=10
    )

    if recommendations.empty:
        print("No recommendations found.")
        return

    print("\nRecommendations:")

    for i, (_, book) in enumerate(recommendations.iterrows(),start=1):
        print(f"{i}) {book['title']} - {book['authors']} - Predicted rating: {book['predicted_rating']:.2f}/5 - Similar Readers: {book['num_users']}")





"""
----------------------
Clear Terminal Helpers 
----------------------
"""   

def clear_terminal():
    os.system("clear")

def pause_and_clear():
    print("\n\n\nPress Spacebar to continue", end="", flush=True)

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)
        key = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    clear_terminal()






"""
---------
Main Menu 
---------
"""

def main():

    clear_terminal()

    while True:

        print("\n\nGoodreads Recommender")
        print("1. Add books to reading list")
        print("2. View reading list")
        print("3. Generate recommendations")
        print("4. Get book metadata")
        print("5. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            add_books()
            pause_and_clear()

        elif choice == "2":
            show_reading_list()
            pause_and_clear()

        elif choice == "3":
            generate_recommendations()
            pause_and_clear()

        elif choice == "4":
            get_book_metadata()
            pause_and_clear()

        elif choice == "5":
            print("Goodbye!")
            break

        else:
            print("Invalid option.")
            pause_and_clear()

if __name__ == "__main__":
    main()