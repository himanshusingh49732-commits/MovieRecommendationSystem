import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json
from PIL import Image, ImageDraw, ImageFont
import os
import hashlib

credits = pd.read_csv('tmdb_5000_credits.csv')
movies_raw = pd.read_csv('tmdb_5000_movies.csv')

# Get the movie_id from the raw data first (it's called 'id' in this CSV)
movies = movies_raw.merge(credits, on='title')
movies = movies[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew', 'vote_average', 'release_date']]
movies = movies.rename(columns={'id': 'movie_id'})

def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)[:3]])
movies['crew'] = movies['crew'].apply(lambda x: [i['name'] for i in ast.literal_eval(x) if i['job'] == 'Director'])
movies['tags'] = movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
movies['tags'] = movies['tags'].apply(lambda x: " ".join(x).lower())

# Extract year from release_date
movies['year'] = pd.to_datetime(movies['release_date'], errors='coerce').dt.year
movies['year'] = movies['year'].fillna(0).astype(int).astype(str)
movies['year'] = movies['year'].replace('0', 'N/A')

# Create posters directory
os.makedirs('posters', exist_ok=True)

# Generate movie posters
def generate_poster(title, rating, year, index):
    """Generate a movie poster image with title and rating."""
    width, height = 200, 300
    
    # Color gradients based on rating
    if rating >= 8:
        color_start = (34, 211, 238)  # Cyan
        color_end = (14, 165, 233)  # Blue
    elif rating >= 6:
        color_start = (56, 189, 248)  # Light Blue
        color_end = (6, 182, 212)  # Teal
    else:
        color_start = (100, 116, 139)  # Gray
        color_end = (71, 85, 105)  # Dark Gray
    
    # Create gradient
    img = Image.new('RGB', (width, height), color_start)
    draw = ImageDraw.Draw(img)
    
    # Draw gradient
    for y in range(height):
        r = int(color_start[0] + (color_end[0] - color_start[0]) * y / height)
        g = int(color_start[1] + (color_end[1] - color_start[1]) * y / height)
        b = int(color_start[2] + (color_end[2] - color_start[2]) * y / height)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    
    # Add text
    try:
        font_large = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    # Draw title
    title_wrapped = title[:25] + "..." if len(title) > 25 else title
    draw.text((10, 50), title_wrapped, fill=(255, 255, 255), font=font_large)
    
    # Draw rating and year
    draw.text((10, 250), f"⭐ {rating}", fill=(255, 255, 255), font=font_small)
    draw.text((120, 250), year, fill=(255, 255, 255), font=font_small)
    
    # Save poster
    poster_path = f"posters/{index}.png"
    img.save(poster_path)
    return poster_path

# Generate posters for all movies
movies['poster_path'] = [generate_poster(row['title'], row['vote_average'], row['year'], idx) 
                         for idx, (_, row) in enumerate(movies.iterrows())]

# Format movie data for display
movies = movies[['movie_id', 'title', 'overview', 'vote_average', 'year', 'poster_path', 'tags']]

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['tags'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

with open('movie_data.pkl', 'wb') as f:
    pickle.dump((movies, cosine_sim), f)

print("movie_data.pkl created successfully!")
print(f"Total movies: {len(movies)}")
print(f"Posters generated: {len(os.listdir('posters'))}")
print(f"Columns: {movies.columns.tolist()}")
