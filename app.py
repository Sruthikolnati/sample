import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Load dataset
movies = pd.read_csv("movies.csv")

# Fill missing values
movies["genres"] = movies["genres"].fillna("")

# Convert text to vectors
cv = CountVectorizer()
matrix = cv.fit_transform(movies["genres"])

# Similarity
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie_name):
    movie_name = movie_name.lower()

    for i in range(len(movies)):
        if movie_name in movies.iloc[i]["title"].lower(): 

            distances = list(enumerate(similarity[i]))
            movies_list = sorted(distances, key=lambda x: x[1], reverse=True)[1:6]

            result = []

            for movie in movies_list:
                result.append(movies.iloc[movie[0]].title)

            return result

    return ["Movie not found"]

# Streamlit UI
st.title("Movie Recommendation System")

movie = st.text_input("Enter Movie Name")

if st.button("Recommend"):
    recommendations = recommend(movie)

    for item in recommendations:
        st.write(item)