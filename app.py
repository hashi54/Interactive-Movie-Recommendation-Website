import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from ast import literal_eval
from dotenv import load_dotenv

load_dotenv()  # Load TMDB key if stored in .env

st.set_page_config(page_title="Movie Recommender", layout="wide")

# -------------------------
# Helper functions
# -------------------------
@st.cache_data(show_spinner=False)
def load_movies(movies_path='movies_metadata.csv', credits_path='credits.csv'):
    df = pd.read_csv(movies_path, low_memory=False)

    keep_cols = []
    for c in ['title', 'overview', 'genres', 'release_date', 'id', 'original_language',
              'poster_path', 'runtime', 'vote_average', 'vote_count']:
        if c in df.columns:
            keep_cols.append(c)
    df = df[keep_cols].copy()

    # Parse release_year
    if 'release_date' in df.columns:
        df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
    else:
        df['release_year'] = np.nan

    df['title'] = df['title'].astype(str)

    # -------------------------
    # Load credits safely
    # -------------------------
    if os.path.exists(credits_path):
        credits = pd.read_csv(credits_path)

        # Rename if needed
        if 'movie_id' in credits.columns and 'id' not in credits.columns:
            credits.rename(columns={'movie_id': 'id'}, inplace=True)

        # ✅ Fix: Match datatypes before merging
        if 'id' in df.columns and 'id' in credits.columns:
            df['id'] = df['id'].astype(str)
            credits['id'] = credits['id'].astype(str)
            df = df.merge(credits[['id', 'cast', 'crew']], on='id', how='left')
        elif 'title' in credits.columns:
            df = df.merge(credits[['title', 'cast', 'crew']], on='title', how='left')

    # -------------------------
    # Extract cast, crew, genres
    # -------------------------
    def get_top_cast(x, n=3):
        if pd.isna(x):
            return ''
        try:
            arr = literal_eval(x)
            return ' '.join([d.get('name', '') for d in arr[:n]])
        except Exception:
            return ''

    def get_director(x):
        if pd.isna(x):
            return ''
        try:
            arr = literal_eval(x)
            for d in arr:
                if d.get('job', '').lower() == 'director':
                    return d.get('name', '')
            return ''
        except Exception:
            return ''

    if 'cast' in df.columns:
        df['cast_text'] = df['cast'].apply(lambda x: get_top_cast(x, 3))
    else:
        df['cast_text'] = ''

    if 'crew' in df.columns:
        df['director'] = df['crew'].apply(get_director)
    else:
        df['director'] = ''

    def parse_genres(x):
        if pd.isna(x):
            return ''
        try:
            arr = literal_eval(x)
            return ' '.join([d.get('name', '') for d in arr])
        except Exception:
            return x.replace('|', ' ') if isinstance(x, str) else ''

    if 'genres' in df.columns:
        df['genres_text'] = df['genres'].apply(parse_genres)
    else:
        df['genres_text'] = ''

    if 'keywords' in df.columns:
        def parse_keywords(x):
            if pd.isna(x): return ''
            try:
                arr = literal_eval(x)
                return ' '.join([d.get('name', '') for d in arr])
            except Exception:
                return x.replace('|', ' ') if isinstance(x, str) else ''
        df['keywords_text'] = df['keywords'].apply(parse_keywords)
    else:
        df['keywords_text'] = ''

    df['overview'] = df['overview'].fillna('')

    # Combine text info
    df['soup'] = (
        df['genres_text'].astype(str) + ' ' +
        df['overview'].astype(str) + ' ' +
        df['cast_text'].astype(str) + ' ' +
        df['director'].astype(str) + ' ' +
        df.get('keywords_text', '').astype(str)
    )

    df = df[df['title'].notna()].reset_index(drop=True)
    df['idx'] = df.index

    return df


@st.cache_data(show_spinner=False)
def build_tfidf(soup_series):
    tfidf = TfidfVectorizer(stop_words='english', max_features=20000)
    tfidf_matrix = tfidf.fit_transform(soup_series)
    return tfidf, tfidf_matrix


def poster_url_from_path(path):
    if not path or path == 'nan' or str(path) == '[]':
        return None
    if not str(path).startswith('/'):
        path = '/' + str(path)
    return f"https://image.tmdb.org/t/p/w500{path}"


# -------------------------
# Load data
# -------------------------
st.sidebar.title("Setup & Data")
st.sidebar.markdown("Place `movies_metadata.csv` (and optionally `credits.csv`) in the app folder.")

movies_path = st.sidebar.text_input("Movies CSV filename", value="movies_metadata.csv")
credits_path = st.sidebar.text_input("Credits CSV filename (optional)", value="credits.csv")

with st.spinner("Loading dataset..."):
    df = load_movies(movies_path, credits_path)

st.sidebar.success(f"Loaded {len(df):,} movies")

# Build TF-IDF
with st.spinner("Building TF-IDF (cached)..."):
    tfidf, tfidf_matrix = build_tfidf(df['soup'])

# -------------------------
# UI
# -------------------------
st.title("🎬 Interactive Movie Recommendation Website")
st.markdown("Answer a few quick questions and get personalized movie suggestions.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Pick your preferences")
    genre_choice = st.selectbox("Choose a genre:",
                                ['Any', 'Action', 'Adventure', 'Animation', 'Comedy', 'Crime',
                                 'Documentary', 'Drama', 'Family', 'Fantasy', 'History',
                                 'Horror', 'Music', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])
    mood_choice = st.selectbox("Choose mood:",
                               ['Any', 'Adventurous', 'Funny', 'Emotional', 'Scary', 'Exciting',
                                'Thought-provoking', 'Relaxed', 'Romantic'])
    era_choice = st.radio("Prefer movies released:", ['Any', 'Before 2010', '2010-2019', '2020 and after'])
    language_choice = st.selectbox("Preferred language:", ['Any'] + sorted(df['original_language'].dropna().unique().tolist()))
    min_vote = st.slider("Minimum rating:", 0.0, 10.0, 6.0, 0.1)

    st.markdown("---")
    st.subheader("Or pick a movie you like (optional)")
    favorite_movie = st.text_input("Start typing a movie title:", value="")
    rec_count = st.slider("Number of recommendations:", 3, 12, 7)

with col2:
    st.subheader("How recommendations are made")
    st.write("""
    This app uses **content-based filtering**:
    - Movie metadata (genres, overview, top cast, director, keywords)
    - TF-IDF vectorization + cosine similarity
    """)

# -------------------------
# Filtering
# -------------------------
filtered = df.copy()

if genre_choice != 'Any':
    filtered = filtered[filtered['genres_text'].str.contains(genre_choice, case=False, na=False)]

if era_choice == 'Before 2010':
    filtered = filtered[filtered['release_year'] < 2010]
elif era_choice == '2010-2019':
    filtered = filtered[(filtered['release_year'] >= 2010) & (filtered['release_year'] <= 2019)]
elif era_choice == '2020 and after':
    filtered = filtered[filtered['release_year'] >= 2020]

if language_choice != 'Any':
    filtered = filtered[filtered['original_language'] == language_choice]

if 'vote_average' in filtered.columns:
    filtered = filtered[filtered['vote_average'].fillna(0) >= min_vote]

if mood_choice != 'Any':
    mood_word = mood_choice.lower()
    filtered = filtered[filtered['soup'].str.contains(mood_word, case=False, na=False)]

favorite_idx = None
if favorite_movie.strip() != "":
    match = df[df['title'].str.contains(favorite_movie.strip(), case=False, na=False)]
    if not match.empty:
        favorite_idx = int(match.iloc[0]['idx'])

if len(filtered) < 10:
    st.warning("Filtering produced a small pool of movies. Try relaxing filters.")

# -------------------------
# Recommendation Logic
# -------------------------
def recommend_from_index(base_idx, pool_idx_list, topn=7):
    base_vec = tfidf_matrix[base_idx]
    pool_vecs = tfidf_matrix[pool_idx_list]
    cosine_scores = linear_kernel(base_vec, pool_vecs).flatten()
    sim_scores = sorted(list(zip(pool_idx_list, cosine_scores)), key=lambda x: x[1], reverse=True)
    sim_scores = [x for x in sim_scores if x[0] != base_idx]
    return sim_scores[:topn]

# -------------------------
# Display Recommendations
# -------------------------
if st.button("Get Recommendations 🎯"):
    if filtered.empty:
        st.error("No movies matched your filters.")
    else:
        pool = filtered['idx'].tolist()
        base = favorite_idx if favorite_idx is not None else pool[0]
        if base not in pool:
            pool = [base] + pool

        with st.spinner("Finding similar movies..."):
            recs = recommend_from_index(base, pool, topn=rec_count)

        st.markdown("<h2 style='text-align:center; color:#ffcc00;'>🎥 Recommended Movies 🎥</h2>", unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (rec_idx, score) in enumerate(recs):
            row = df.loc[df['idx'] == rec_idx].iloc[0]
            title = row['title']
            year = int(row['release_year']) if not pd.isna(row['release_year']) else 'N/A'
            overview = row['overview'][:300] + ('...' if len(row['overview']) > 300 else '')
            poster = poster_url_from_path(row.get('poster_path', None))
            rating = row.get('vote_average', None)

            col = cols[i % 3]
            with col:
                st.markdown(f"<h3 style='text-align:center; color:gold;'>{title} ({year})</h3>", unsafe_allow_html=True)
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.write("(No poster available)")
                if rating:
                    st.markdown(f"<p style='text-align:center;'>⭐ <b>{rating}</b></p>", unsafe_allow_html=True)
                st.write(overview)
                st.markdown(f"<p style='text-align:center; color:#999;'>Similarity: {score:.3f}</p>", unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        st.subheader("Based on")
        base_row = df.loc[df['idx'] == base].iloc[0]
        st.markdown(f"### 🎞️ {base_row['title']} ({int(base_row['release_year']) if not pd.isna(base_row['release_year']) else 'N/A'})")
        if 'poster_path' in base_row and not pd.isna(base_row['poster_path']):
            st.image(poster_url_from_path(base_row['poster_path']), use_container_width=True)
        st.write(base_row['overview'][:600])
