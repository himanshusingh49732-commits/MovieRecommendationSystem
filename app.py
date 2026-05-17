import streamlit as st
import pandas as pd
import pickle
import os

# Streamlit Page Config

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Load processed movie data

@st.cache_data(show_spinner=False)
def load_data():
    with open('movie_data.pkl', 'rb') as file:
        movies, cosine_sim = pickle.load(file)
    # Create a dictionary for quick lookup by title
    movies_dict = {row['title']: row.to_dict() for _, row in movies.iterrows()}
    return movies, cosine_sim, movies_dict

movies, cosine_sim, movies_dict = load_data()

# Recommendation Logic

def get_recommendations(title, cosine_sim=cosine_sim):
    try:
        idx = movies[movies['title'] == title].index[0]
    except IndexError:
        return pd.DataFrame(columns=['title', 'movie_id'])

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]  # top 10 similar
    movie_indices = [i[0] for i in sim_scores]
    return movies[['title', 'movie_id']].iloc[movie_indices]


# TMDB Helper (uses local data, no API calls)

def fetch_movie_details(title: str, movie_data: dict):
    """
    Get movie details from local pickle data (no API calls needed).
    """
    try:
        # Find the movie in the data
        movie = movie_data.get(title)
        if not movie:
            return {
                "title": "Unknown Title",
                "overview": "Movie not found.",
                "rating": "N/A",
                "year": "N/A",
                "poster_path": None,
            }
        
        # Extract overview, truncate if needed
        overview = movie.get("overview", "No overview available.")
        if len(overview) > 190:
            overview = overview[:187] + "..."
        
        return {
            "title": movie.get("title", "Unknown Title"),
            "overview": overview,
            "rating": round(movie.get("vote_average", 0), 1) if isinstance(movie.get("vote_average"), (int, float)) else "N/A",
            "year": str(movie.get("year", "N/A")),
            "poster_path": movie.get("poster_path"),
        }
    except Exception as e:
        print("Error fetching movie details:", e)
        return {
            "title": "Unknown Title",
            "overview": "Could not fetch details.",
            "rating": "N/A",
            "year": "N/A",
            "poster_path": None,
        }



# Global Styling 

st.markdown("""
    <style>
        /* Uniform neon night background */
        html, body, .stApp, [class*="stApp"], .block-container {
            background: radial-gradient(circle at top, #020617 0, #020617 40%, #020617 100%) !important;
            color: #e5f2ff;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            max-width: 1200px;
        }

        /* Subtle grid / scanline vibe (overlay) */
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background-image:
                linear-gradient(rgba(15,23,42,0.5) 1px, transparent 1px),
                linear-gradient(90deg, rgba(15,23,42,0.6) 1px, transparent 1px);
            background-size: 0.5px 12px, 12px 0.5px;
            opacity: 0.18;
            z-index: -1;
        }

        /* Title + Subtitle */
        .app-title {
            text-align: center;
            font-size: 40px;
            font-weight: 800;
            color: #38bdf8;
            margin-top: 5px;
            letter-spacing: 1.6px;
            text-shadow: 0 0 16px rgba(56,189,248,0.8);
        }
        .app-subtitle {
            text-align: center;
            font-size: 16px;
            color: #a5b4fc;
            margin-bottom: 30px;
            opacity: 0.9;
        }

        /* Movie cards – glassy neon */
        .movie-card {
            background: radial-gradient(circle at top left, rgba(56,189,248,0.16), rgba(15,23,42,0.96));
            border-radius: 18px;
            padding: 12px;
            margin-bottom: 18px;
            box-shadow: 0 12px 30px rgba(15,23,42,0.9);
            border: 1px solid rgba(56,189,248,0.35);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            backdrop-filter: blur(8px);
            transition: all 0.16s ease-in-out;
        }
        .movie-card:hover {
            transform: translateY(-5px) scale(1.015);
            box-shadow: 0 18px 40px rgba(15,23,42,1);
            border-color: rgba(125,211,252,0.85);
        }

        .poster-img {
            width: 100%;
            height: 300px;
            border-radius: 14px;
            margin-bottom: 10px;
            box-shadow: 0 10px 20px rgba(15,23,42,1);
            transition: transform 0.16s ease-in-out, box-shadow 0.16s ease-in-out;
            object-fit: cover;
            background: linear-gradient(135deg, #0ea5e9, #38bdf8, #06b6d4);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            text-align: center;
            padding: 10px;
            font-size: 14px;
        }
        .movie-card:hover .poster-img {
            transform: scale(1.03);
            box-shadow: 0 14px 30px rgba(15,23,42,1);
        }

        .movie-title {
            font-size: 15px;
            font-weight: 700;
            color: #e5f2ff;
            margin-bottom: 4px;
        }

        .movie-meta {
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            margin-bottom: 6px;
            color: #bae6fd;
        }

        .movie-year {
            opacity: 0.85;
        }

        .movie-rating {
            background: radial-gradient(circle, #22d3ee 0%, #0ea5e9 60%, #0369a1 100%);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 11px;
            border: 1px solid #7dd3fc;
            color: #0b1120;
        }

        .movie-overview {
            font-size: 12px;
            color: #e0f2fe;
            opacity: 0.94;
            line-height: 1.35;
        }

        /* Main button */
        .stButton>button {
            border-radius: 999px;
            background: linear-gradient(90deg, #0ea5e9, #22d3ee);
            color: #020617;
            font-weight: 700;
            border: none;
            padding: 0.6rem 1.9rem;
            cursor: pointer;
            box-shadow: 0 10px 24px rgba(15,23,42,1);
        }
        .stButton>button:hover {
            filter: brightness(1.06);
            box-shadow: 0 14px 30px rgba(15,23,42,1);
        }

        /* Selectbox label */
        label[data-baseweb="typography"] {
            font-weight: 600;
            font-size: 14px;
        }
    </style>
""", unsafe_allow_html=True)

# Main UI

st.markdown('<div class="app-title">Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Futuristic ML-powered movie recommendations with TMDB data</div>', unsafe_allow_html=True)

selected_movie = st.selectbox(
    "Choose a movie to get similar recommendations",
    sorted(movies['title'].values)
)

if st.button("⚡ Get Recommendations"):
    with st.spinner("Scanning the grid for similar vibes..."):
        rec_df = get_recommendations(selected_movie)

        if rec_df.empty:
            st.error("No recommendations found for this movie.")
        else:
            st.markdown("### 🔷 Top 10 Recommendations")
            st.write("")

            # Show in rows of 5 (2 rows)
            for start in range(0, len(rec_df), 5):
                cols = st.columns(5)
                for col, (_, row) in zip(cols, rec_df.iloc[start:start+5].iterrows()):
                    movie_title = row["title"]
                    details = fetch_movie_details(movie_title, movies_dict)

                    with col:
                        # Display poster image
                        if details['poster_path'] and os.path.exists(details['poster_path']):
                            st.image(details['poster_path'], use_container_width=True)
                        else:
                            st.write("📽️")
                        
                        # Movie details
                        st.markdown(f"**{details['title']}**")
                        st.caption(f"⭐ {details['rating']} • {details['year']}")
                        st.caption(details['overview'])