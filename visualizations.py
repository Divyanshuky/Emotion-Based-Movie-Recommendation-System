"""
Visualization Module for Movie Recommendation System
Creates insightful visualizations of the movie dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from movie_recommender import MovieRecommendationSystem
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def create_visualizations(recommender):
    """
    Create comprehensive visualizations of the movie dataset
    """
    df = recommender.df
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Rating Distribution
    ax1 = plt.subplot(3, 3, 1)
    df['IMDB_Rating'].hist(bins=30, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('IMDB Rating', fontsize=10)
    ax1.set_ylabel('Frequency', fontsize=10)
    ax1.set_title('Distribution of IMDB Ratings', fontsize=12, fontweight='bold')
    ax1.axvline(df['IMDB_Rating'].mean(), color='red', linestyle='--', 
                label=f'Mean: {df["IMDB_Rating"].mean():.2f}')
    ax1.legend()
    
    # 2. Top 10 Genres
    ax2 = plt.subplot(3, 3, 2)
    genre_counts = df['Genre'].str.split(', ').explode().value_counts().head(10)
    genre_counts.plot(kind='barh', ax=ax2, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Number of Movies', fontsize=10)
    ax2.set_ylabel('Genre', fontsize=10)
    ax2.set_title('Top 10 Movie Genres', fontsize=12, fontweight='bold')
    
    # 3. Mood Category Distribution
    ax3 = plt.subplot(3, 3, 3)
    mood_counts = df['mood_category'].value_counts()
    colors = ['#90EE90', '#FFD700', '#ADD8E6', '#FFA07A', '#FF6347']
    ax3.pie(mood_counts.values, labels=mood_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax3.set_title('Movie Mood Distribution', fontsize=12, fontweight='bold')
    
    # 4. Movies per Year
    ax4 = plt.subplot(3, 3, 4)
    # Convert Released_Year to numeric, handling non-numeric values
    df_year = df.copy()
    df_year['Year_Numeric'] = pd.to_numeric(df_year['Released_Year'], errors='coerce')
    df_year = df_year.dropna(subset=['Year_Numeric'])
    
    year_counts = df_year['Year_Numeric'].value_counts().sort_index()
    ax4.plot(year_counts.index, year_counts.values, marker='o', linewidth=2, markersize=4)
    ax4.set_xlabel('Year', fontsize=10)
    ax4.set_ylabel('Number of Movies', fontsize=10)
    ax4.set_title('Movies Released per Year', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Top 10 Directors
    ax5 = plt.subplot(3, 3, 5)
    top_directors = df['Director'].value_counts().head(10)
    top_directors.plot(kind='barh', ax=ax5, color='coral', edgecolor='black')
    ax5.set_xlabel('Number of Movies', fontsize=10)
    ax5.set_ylabel('Director', fontsize=10)
    ax5.set_title('Top 10 Directors', fontsize=12, fontweight='bold')
    
    # 6. Rating vs Sentiment
    ax6 = plt.subplot(3, 3, 6)
    scatter = ax6.scatter(df['sentiment_compound'], df['IMDB_Rating'], 
                         alpha=0.5, c=df['IMDB_Rating'], cmap='viridis', s=30)
    ax6.set_xlabel('Sentiment Score', fontsize=10)
    ax6.set_ylabel('IMDB Rating', fontsize=10)
    ax6.set_title('IMDB Rating vs Sentiment Score', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax6, label='Rating')
    
    # 7. Runtime Distribution
    ax7 = plt.subplot(3, 3, 7)
    df['Runtime_minutes'].dropna().hist(bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
    ax7.set_xlabel('Runtime (minutes)', fontsize=10)
    ax7.set_ylabel('Frequency', fontsize=10)
    ax7.set_title('Movie Runtime Distribution', fontsize=12, fontweight='bold')
    ax7.axvline(df['Runtime_minutes'].mean(), color='red', linestyle='--',
                label=f'Mean: {df["Runtime_minutes"].mean():.0f} min')
    ax7.legend()
    
    # 8. Rating by Mood Category
    ax8 = plt.subplot(3, 3, 8)
    mood_ratings = df.groupby('mood_category')['IMDB_Rating'].mean().sort_values()
    mood_ratings.plot(kind='bar', ax=ax8, color='mediumpurple', edgecolor='black')
    ax8.set_xlabel('Mood Category', fontsize=10)
    ax8.set_ylabel('Average IMDB Rating', fontsize=10)
    ax8.set_title('Average Rating by Mood Category', fontsize=12, fontweight='bold')
    ax8.set_xticklabels(ax8.get_xticklabels(), rotation=45, ha='right')
    
    # 9. Top Rated Movies
    ax9 = plt.subplot(3, 3, 9)
    top_movies = df.nlargest(10, 'IMDB_Rating')[['Series_Title', 'IMDB_Rating']]
    ax9.barh(range(len(top_movies)), top_movies['IMDB_Rating'], color='gold', edgecolor='black')
    ax9.set_yticks(range(len(top_movies)))
    ax9.set_yticklabels(top_movies['Series_Title'], fontsize=8)
    ax9.set_xlabel('IMDB Rating', fontsize=10)
    ax9.set_title('Top 10 Highest Rated Movies', fontsize=12, fontweight='bold')
    ax9.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('movie_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    print(" Visualization saved as 'movie_analysis_dashboard.png'")
    
    return fig


def create_emotion_analysis_chart(recommender):
    """
    Create visualization showing how different emotions map to movie recommendations
    """
    # Sample emotions
    emotions = [
        "I'm feeling very sad and depressed",
        "I'm so stressed and anxious",
        "I'm feeling bored and tired",
        "I'm a bit down today",
        "I'm feeling neutral",
        "I'm pretty good",
        "I'm feeling happy",
        "I'm feeling amazing and excited!"
    ]
    
    sentiment_scores = []
    for emotion in emotions:
        sentiment = recommender.sentiment_analyzer.analyze_sentiment(emotion)
        sentiment_scores.append(sentiment['compound'])
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Chart 1: Emotion Sentiment Scores
    colors = ['darkred' if s < -0.3 else 'orange' if s < 0 else 'lightblue' if s < 0.3 else 'darkgreen' 
              for s in sentiment_scores]
    bars = ax1.barh(range(len(emotions)), sentiment_scores, color=colors, edgecolor='black')
    ax1.set_yticks(range(len(emotions)))
    ax1.set_yticklabels([e[:40] + '...' if len(e) > 40 else e for e in emotions], fontsize=9)
    ax1.set_xlabel('Sentiment Score', fontsize=11)
    ax1.set_title('Emotion to Sentiment Score Mapping', fontsize=13, fontweight='bold')
    ax1.axvline(0, color='black', linestyle='-', linewidth=0.8)
    ax1.grid(axis='x', alpha=0.3)
    
    # Add score labels
    for i, (bar, score) in enumerate(zip(bars, sentiment_scores)):
        ax1.text(score + 0.02 if score > 0 else score - 0.02, i, f'{score:.3f}',
                va='center', ha='left' if score > 0 else 'right', fontsize=8)
    
    # Chart 2: Recommendation Strategy
    strategies = []
    for score in sentiment_scores:
        if score < -0.3:
            strategies.append('Uplifting')
        elif score < 0:
            strategies.append('Balanced Positive')
        elif score < 0.3:
            strategies.append('Maintain Positive')
        else:
            strategies.append('Sustain High Spirits')
    
    strategy_counts = pd.Series(strategies).value_counts()
    colors_pie = ['#FF6B6B', '#FFA500', '#4ECDC4', '#45B7D1']
    ax2.pie(strategy_counts.values, labels=strategy_counts.index, autopct='%1.1f%%',
            colors=colors_pie, startangle=90, textprops={'fontsize': 10})
    ax2.set_title('Recommendation Strategy Distribution', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('emotion_analysis_chart.png', dpi=300, bbox_inches='tight')
    print(" Emotion analysis chart saved as 'emotion_analysis_chart.png'")
    
    return fig


def create_genre_mood_heatmap(recommender):
    """
    Create heatmap showing relationship between genres and moods
    """
    df = recommender.df
    
    # Get top genres
    top_genres = df['Genre'].str.split(', ').explode().value_counts().head(12).index
    
    # Create genre-mood matrix
    genre_mood_data = []
    for genre in top_genres:
        genre_movies = df[df['Genre'].str.contains(genre, case=False, na=False)]
        mood_dist = genre_movies['mood_category'].value_counts()
        genre_mood_data.append(mood_dist)
    
    # Create DataFrame
    heatmap_df = pd.DataFrame(genre_mood_data, index=top_genres).fillna(0)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(heatmap_df, annot=True, fmt='.0f', cmap='YlOrRd', 
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Number of Movies'})
    ax.set_xlabel('Mood Category', fontsize=12)
    ax.set_ylabel('Genre', fontsize=12)
    ax.set_title('Genre vs Mood Category Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('genre_mood_heatmap.png', dpi=300, bbox_inches='tight')
    print(" Genre-mood heatmap saved as 'genre_mood_heatmap.png'")
    
    return fig


def main():
    """
    Generate all visualizations
    """
    print("=" * 80)
    print(" " * 25 + "GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    print("\n Loading data and creating recommender system...")
    recommender = MovieRecommendationSystem('imdb_top_1000.csv')
    
    print("\n Creating comprehensive dashboard...")
    create_visualizations(recommender)
    
    print("\n Creating emotion analysis chart...")
    create_emotion_analysis_chart(recommender)
    
    print("\n Creating genre-mood heatmap...")
    create_genre_mood_heatmap(recommender)
    
    print("\n" + "=" * 80)
    print(" All visualizations generated successfully!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  1. movie_analysis_dashboard.png")
    print("  2. emotion_analysis_chart.png")
    print("  3. genre_mood_heatmap.png")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
