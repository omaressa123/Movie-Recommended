import streamlit as st
import pickle
from sklearn.metrics.pairwise import linear_kernel

# Load data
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

# ----------- Streamlit UI ------------
st.set_page_config(page_title="🎬 Movie Recommendation", layout="wide")

st.title("🎥 Movie Recommendation System")
st.markdown("Find similar movies based on your favorite film!")

# Input
with st.sidebar:
    st.header("⚙️ Settings")
    movie_name = st.text_input("🎬 Enter a film name :")
    top_n = st.slider("📊 Number of recommendations :", 1, 20, 5)
    st.markdown("---")
    st.markdown("Made with ❤️ using **Streamlit**")

if st.sidebar.button("🔍 Show Recommendations"):
    results = recommend_movies(movie_name, top_n)
    if results is None:
        st.error(f"❌ Film '{movie_name}' not found.")
    else:
        st.success(f"✅ Found {len(results)} recommendations for **{movie_name}**")

        # Display as cards
        for _, row in results.iterrows():
            with st.container():
                col1, col2 = st.columns([1,3])
                with col1:
                    # Placeholder image
                    st.image("https://via.placeholder.com/150", caption=row['title'], use_column_width=True)
                with col2:
                    st.subheader(row['title'])
                    st.markdown(f"**Release Date:** {row['release_date']}")
                    st.markdown(f"⭐ **Rating:** {row['vote_average']} (Votes: {row['vote_count']})")
                st.markdown("---")
