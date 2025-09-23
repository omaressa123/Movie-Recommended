import streamlit as st
import pickle
import requests
from sklearn.metrics.pairwise import linear_kernel

# 🔑 TMDB API Key
API_KEY = "a171778df0c4e958ff41eda7b92e3ef3"  

def get_poster(title):
    """Fetch poster image from TMDB API"""
    url = f"https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={title}"
    response = requests.get(url).json()
    if response.get("results"):
        poster_path = response["results"][0].get("poster_path")
        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
    return "https://via.placeholder.com/200x300?text=No+Image"

# 📂 Load Data
with open("movie_recommender.pkl", "rb") as f:
    df, tfidf_matrix = pickle.load(f)

def recommend(movie_index, tfidf_matrix, top_n=10):
    sim = linear_kernel(tfidf_matrix[movie_index], tfidf_matrix).flatten()
    top_idx = sim.argsort()[-top_n-1:-1][::-1]
    return top_idx

def recommend_movies(title, n=10):
    idx = df[df['title'].str.lower() == title.lower()].index
    if len(idx) == 0:
        return None
    idx = idx[0]
    movie_indices = recommend(idx, tfidf_matrix, top_n=n)
    return df.iloc[movie_indices]

# 🎨 Streamlit UI
st.set_page_config(page_title="🎬 Movie Recommendation", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stImage img {border-radius: 12px;}
    .stButton>button {
        background-color: #FF4B4B;
        color: white;
        border-radius: 8px;
        font-size: 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎥 Movie Recommendation System")
st.markdown("Find similar movies based on your favorite film!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    movie_name = st.text_input("🎬 Enter a film name :")
    top_n = st.slider("📊 Number of recommendations :", 1, 20, 5)
    st.markdown("---")
    st.markdown("Made with ❤️ using **Streamlit**")

# Recommendations
if st.sidebar.button("🔍 Show Recommendations"):
    results = recommend_movies(movie_name, top_n)
    if results is None:
        st.error(f"❌ Film '{movie_name}' not found.")
    else:
        st.success(f"✅ Found {len(results)} recommendations for **{movie_name}**")

        # Display in cards
        for _, row in results.iterrows():
            with st.container():
                col1, col2 = st.columns([1,3])
                with col1:
                    poster_url = get_poster(row['title'])
                    st.image(poster_url, caption=row['title'], use_column_width=True)
                with col2:
                    st.subheader(row['title'])
                    st.markdown(f"**Release Date:** {row['release_date']}")
                    st.markdown(f"⭐ **Rating:** {row['vote_average']} (Votes: {row['vote_count']})")
                st.markdown("---")
