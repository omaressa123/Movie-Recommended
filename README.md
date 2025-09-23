# 🎬 Movie Recommendation System  

A content-based movie recommender system built with **Python, Scikit-learn, and Streamlit**.  
It uses **TF-IDF** to process movie descriptions and metadata, then applies **cosine similarity (linear kernel)** to recommend similar movies.  
The web interface is powered by **Streamlit**, with posters fetched from the **TMDB API**.  

---

## 🚀 Features  
- ✅ Search for any movie by title  
- ✅ Get top N similar movies based on overview, genres, cast, crew, and keywords  
- ✅ Movie posters displayed using TMDB API  
- ✅ Interactive web interface with Streamlit  
- ✅ Scalable (tested with ~930k movies dataset)  

---

## 📊 System Workflow  

flowchart TD
    A[User Input: Movie Title] --> B[Preprocessed with TF-IDF]
    B --> C[Linear Kernel Similarity]
    C --> D[Top N Similar Movies]
    D --> E[Fetch Posters from TMDB API]
    E --> F[Display in Streamlit UI]
📁 movie-recommender
│── 📄 app.py              # Streamlit app
│── 📄 movie_recommender.pkl  # Saved data + TF-IDF matrix
│── 📄 README.md           # Documentation
│── 📄 requirements.txt    # Dependencies

Install dependencies
pip install -r requirements.txt

Run the app
streamlit run app.py

http://localhost:8501
