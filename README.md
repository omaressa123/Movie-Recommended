# 🎬 Movie Recommendation System  

This is a movie recommendation system built with Flask for the backend and a simple HTML, CSS, and JavaScript frontend. The system recommends movies based on a given movie title by utilizing a pre-trained model.

## Features

*   **Movie Recommendations:** Get a list of similar movies based on your input.
*   **Movie Posters:** Displays movie posters fetched from the TMDB API.
*   **Responsive Web Interface:** A user-friendly interface with a dark theme.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd elevoo
    ```

2.  **Install dependencies:**
    ```bash
    pip install Flask requests scikit-learn pandas
    ```

3.  **Run the application:**
    ```bash
    python app.py
    ```

4.  **Access the application:**
    Open your web browser and go to `http://127.0.0.1:5000/`

## Project Structure

*   `app.py`: The Flask backend application, handling recommendations and serving static files.
*   `movie_recommender.pkl`: The pre-trained machine learning model for movie recommendations.
*   `TMDB_movie_dataset_v11.csv`: The dataset used for training the recommender.
*   `templates/index.html`: The main HTML file for the web interface.
*   `static/style.css`: Stylesheet for the web interface.
*   `static/script.js`: Client-side JavaScript for handling recommendations.

## API Key

An API key for TMDB is used to fetch movie posters. This is hardcoded in `app.py` for simplicity in this example.

## Future Enhancements

*   User authentication and personalized recommendations.
*   More advanced recommendation algorithms.
*   Integration with a database for movie details.
*   Improved UI/UX.
