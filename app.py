import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
import ast

# Load datasets
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

# Merge both datasets
movies = movies.merge(credits, on="title")

# Display first 5 rows
print(movies.head())

# Display column names
print(movies.columns)

# Select only required columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

# Display first 5 rows of selected columns
print(movies.head())

# Keep only required columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

# Display selected columns
print(movies.head())

import ast

def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

print(movies[['title', 'genres']].head())

# Extract top 3 cast members
def convert3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
            counter += 1
        else:
            break
    return L

movies['cast'] = movies['cast'].apply(convert3)

print(movies[['title', 'cast']].head())

# Extract director from crew
def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            L.append(i['name'])
            break
    return L

movies['crew'] = movies['crew'].apply(fetch_director)

print(movies[['title', 'crew']].head())

# Create tags column

movies['overview'] = movies['overview'].fillna("")

movies['tags'] = movies.apply(
    lambda row: str(row['overview']) + " " +
                str(row['genres']) + " " +
                str(row['keywords']) + " " +
                str(row['cast']) + " " +
                str(row['crew']),
    axis=1
)

print(movies[['title', 'tags']].head())

from sklearn.feature_extraction.text import CountVectorizer

# Convert tags into vectors
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(movies['tags']).toarray()

print(vectors.shape)

from sklearn.feature_extraction.text import CountVectorizer

# Convert tags into vectors
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(movies['tags']).toarray()

print(vectors.shape)

from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity
similarity = cosine_similarity(vectors)

print(similarity.shape)

def recommend(movie):
    # Find movie index
    index = movies[movies['title'] == movie].index[0]

    # Get similarity scores
    distances = similarity[index]

    # Sort movies by similarity
    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    # Print top 5 recommendations
    for i in movies_list[1:6]:
        print(movies.iloc[i[0]].title)


# Test recommendation
recommend("Avatar")

import plotly.express as px

def recommend_with_chart(movie):
    index = movies[movies['title'] == movie].index[0]

    distances = similarity[index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    names = []
    scores = []

    for i in movies_list[1:6]:
        names.append(movies.iloc[i[0]].title)
        scores.append(round(i[1] * 100, 2))

    # Create chart
    fig = px.bar(
        x=scores,
        y=names,
        orientation='h',
        labels={
            'x': 'Similarity %',
            'y': 'Movies'
        },
        title=f"Movies similar to {movie}"
    )

    fig.show()


st.title("🎬 Movie Recommendation Engine")

selected_movie = st.selectbox(
    "Choose a movie",
    movies['title'].values
)

if st.button("Recommend"):

    index = movies[movies['title'] == selected_movie].index[0]

    distances = similarity[index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    st.subheader("Top 5 Recommended Movies")

    names = []
    scores = []

    for i in movies_list[1:6]:
        movie_name = movies.iloc[i[0]].title
        score = round(i[1] * 100, 2)

        names.append(movie_name)
        scores.append(score)

        st.write(f"🎥 {movie_name} - {score}% Similar")

    fig = px.bar(
        x=scores,
        y=names,
        orientation='h',
        labels={
            "x": "Similarity %",
            "y": "Movies"
        },
        title=f"Similar Movies to {selected_movie}"
    )

    st.plotly_chart(fig)