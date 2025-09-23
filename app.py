from flask import Flask, render_template, request, jsonify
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

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend_api():
    data = request.get_json()
    movie_title = data.get('movie')
    if not movie_title:
        return jsonify({'error': 'Movie title not provided'}), 400

    recommended_movies = recommend_movies(movie_title)

    if recommended_movies is None:
        return jsonify({'error': f'Movie \'{movie_title}\' not found.'}), 404

    movies_with_posters = []
    for _, row in recommended_movies.iterrows():
        poster_url = get_poster(row['title'])
        movies_with_posters.append({
            'title': row['title'],
            'poster_url': poster_url
        })

    return jsonify(movies_with_posters)


if __name__ == '__main__':
    app.run(debug=True)
