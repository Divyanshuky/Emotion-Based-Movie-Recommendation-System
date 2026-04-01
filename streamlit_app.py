import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from movie_recommender import (
    MovieRecommendationSystem, 
    HybridEmotionDetector,
    RecommendationEvaluator
)
import time
import sqlite3

# Page configuration
st.set_page_config(
    page_title=" AI Movie Recommender Pro",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {padding: 0rem 1rem;}
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    .explanation-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-left: 4px solid #667eea;
    }
    .feedback-buttons {
        display: flex;
        gap: 10px;
        margin-top: 10px;
    }
    h1 {color: #1f2937; font-weight: 800;}
    h2, h3 {color: #374151;}
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'recommender' not in st.session_state:
    with st.spinner(' Initializing AI Movie Recommender...'):
        st.session_state.recommender = MovieRecommendationSystem('imdb_top_1000.csv')
    st.success(' System ready!')

if 'user_id' not in st.session_state:
    st.session_state.user_id = 'user_' + str(int(time.time()))

if 'history' not in st.session_state:
    st.session_state.history = []

if 'transition_stage' not in st.session_state:
    st.session_state.transition_stage = 0

recommender = st.session_state.recommender

# Header
st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1> AI Movie Recommender Pro</h1>
        <p style='font-size: 1.2rem; color: #6b7280;'>
            Powered by Hybrid ML | Emotion AI | Personalized Learning
        </p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=100)
    st.markdown(f"##  User: `{st.session_state.user_id[:12]}...`")
    
    st.markdown("---")
    st.markdown("##  Navigation")
    
    page = st.radio(
        "Choose a feature:",
        [" Mood Recommendations", 
         " Similar Movies", 
         " Browse by Genre",
         " Analytics & Stats",
         " ML Comparison",
         " History"],
        label_visibility="collapsed"
    )
    

# Main content
if page == " Mood Recommendations":
    st.markdown("## AI-Powered Mood Recommendations")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Express Your Emotions")
        
        # Quick mood buttons
        st.markdown("**Quick Select:**")
        mood_cols = st.columns(4)
        
        preset_moods = {
            " Happy": "I'm feeling happy and joyful",
            " Sad": "I'm feeling sad and down",
            " Stressed": "I'm stressed and anxious",
            " Tired": "I'm tired and exhausted"
        }
        
        selected_preset = None
        for idx, (emoji, mood_text) in enumerate(preset_moods.items()):
            with mood_cols[idx]:
                if st.button(emoji):
                    selected_preset = mood_text
        
        # Custom mood input
        user_mood = st.text_area(
            "Or describe your mood:",
            value=selected_preset if selected_preset else "",
            placeholder="e.g., 'I'm feeling lonely and need cheering up'",
            height=100
        )
        
        # Advanced settings
        with st.expander(" Advanced Settings"):
            num_recs = st.slider("Number of recommendations:", 3, 20, 10)
            
            detection_method = st.selectbox(
                "Emotion detection method:",
                ["hybrid", "lexicon", "ml"],
                help="Hybrid combines both lexicon-based and ML approaches"
            )
            
            st.session_state.transition_stage = st.slider(
                "Mood transition stage:",
                0, 2, 0,
                help="0=Initial comfort, 1=Intermediate, 2=Full uplift"
            )
        
        # Submit button
        if st.button(" Get Recommendations", type="primary"):
            if user_mood.strip():
                with st.spinner(" Analyzing emotions..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    # Get hybrid recommendations
                    recommendations, emotion_result, metrics = recommender.get_hybrid_recommendations(
                        user_mood,
                        user_id=st.session_state.user_id,
                        num_recommendations=num_recs,
                        transition_stage=st.session_state.transition_stage,
                        detection_method=detection_method
                    )
                    
                    st.session_state.current_recommendations = recommendations
                    st.session_state.current_emotion = emotion_result
                    st.session_state.current_metrics = metrics
                    
                    # Display results
                    st.success(" AI has found perfect movies for you!")
                    
                    # Emotion analysis sidebar
                    with col2:
                        st.markdown("###  Emotion Analysis")
                        
                        # Sentiment gauge
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=emotion_result['sentiment'],
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Mood Score"},
                            gauge={
                                'axis': {'range': [-1, 1]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [-1, -0.3], 'color': "#fee2e2"},
                                    {'range': [-0.3, 0.3], 'color': "#fef3c7"},
                                    {'range': [0.3, 1], 'color': "#d1fae5"}
                                ],
                                'threshold': {'line': {'color': "red", 'width': 4}, 'value': 0}
                            }
                        ))
                        fig.update_layout(height=250)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Detection details
                        st.markdown(f"""
                        <div class='metric-card'>
                            <h4>Detected Emotion</h4>
                            <h2 style='color: #667eea;'>{emotion_result['emotion'].title()}</h2>
                            <p>Confidence: {emotion_result['confidence']:.2%}</p>
                            <p>Method: {emotion_result.get('dominant_method', emotion_result['method'])}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if 'lexicon_emotion' in emotion_result:
                            st.info(f"""
                            **Comparison:**  
                            Lexicon: {emotion_result['lexicon_emotion']}  
                            ML: {emotion_result['ml_emotion']}
                            """)
                    
                    # Display recommendations
                    st.markdown("---")
                    st.markdown("##  Your Personalized Recommendations")
                    
                    # Metrics summary
                    metric_cols = st.columns(3)
                    with metric_cols[0]:
                        st.metric("Diversity Score", f"{metrics['diversity']:.2%}")
                    with metric_cols[1]:
                        st.metric("Avg Rating", f"{metrics['avg_rating']:.1f}/10")
                    with metric_cols[2]:
                        st.metric("Total Movies", metrics['count'])
                    
                    # Movie cards
                    for idx, (_, movie) in enumerate(recommendations.iterrows(), 1):
                        with st.expander(
                            f"#{idx} - {movie['Series_Title']} ({movie['Released_Year']}) ⭐ {movie['IMDB_Rating']}/10",
                            expanded=(idx <= 3)
                        ):
                            movie_col1, movie_col2 = st.columns([2, 1])
                            
                            with movie_col1:
                                st.markdown(f"** Genre:** {movie['Genre']}")
                                st.markdown(f"** Director:** {movie['Director']}")
                                st.markdown(f"** Runtime:** {movie['Runtime']}")
                                
                                # XAI Explanation
                                if 'explanation' in movie:
                                    st.markdown(f"""
                                    <div class='explanation-box'>
                                        <strong> Why recommended:</strong><br>
                                        {movie['explanation']}
                                    </div>
                                    """, unsafe_allow_html=True)
                                
                                st.markdown(f"** Overview:** {movie['Overview']}")
                            
                            with movie_col2:
                                st.metric("IMDB Rating", f"{movie['IMDB_Rating']}/10")
                                st.metric("Match Score", f"{movie['composite_score']:.1f}")
                                
                                # Feedback buttons
                                st.markdown("**Rate this recommendation:**")
                                feedback_col1, feedback_col2 = st.columns(2)
                                
                                with feedback_col1:
                                    if st.button("👍 Like", key=f"like_{idx}"):
                                        recommender.save_user_feedback(
                                            st.session_state.user_id,
                                            movie['Series_Title'],
                                            movie.name,
                                            liked=True
                                        )
                                        st.success("Saved!")
                                
                                with feedback_col2:
                                    if st.button("👎 Dislike", key=f"dislike_{idx}"):
                                        recommender.save_user_feedback(
                                            st.session_state.user_id,
                                            movie['Series_Title'],
                                            movie.name,
                                            liked=False
                                        )
                                        st.info("Noted!")
            else:
                st.warning(" Please describe your mood first!")

elif page == " Similar Movies":
    st.markdown("##  Content-Based Movie Similarity")
    
    all_movies = recommender.df['Series_Title'].tolist()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_movie = st.selectbox("Select a movie:", all_movies, index=0)
        num_similar = st.slider("Number of similar movies:", 3, 20, 10)
        
        if st.button("🎬 Find Similar Movies", type="primary"):
            with st.spinner(f"🔎 Analyzing content similarity..."):
                similar_movies = recommender.get_similar_movies(selected_movie, num_similar)
                
                if similar_movies is not None:
                    st.success(f"✨ Found {len(similar_movies)} similar movies!")
                    
                    with col2:
                        original = recommender.df[recommender.df['Series_Title'] == selected_movie].iloc[0]
                        st.markdown("### Original Movie")
                        st.markdown(f"""
                        <div class='metric-card'>
                            <h3>{original['Series_Title']}</h3>
                            <p><strong>Genre:</strong> {original['Genre']}</p>
                            <p><strong>Rating:</strong>  {original['IMDB_Rating']}/10</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.markdown("##  Similar Movies (Content-Based)")
                    
                    for idx, (_, movie) in enumerate(similar_movies.iterrows(), 1):
                        with st.expander(f"#{idx} - {movie['Series_Title']} ({movie['Released_Year']})  {movie['IMDB_Rating']}/10"):
                            st.markdown(f"**Similarity Score:** {movie['similarity_score']:.3f}")
                            st.markdown(f"**Genre:** {movie['Genre']}")
                            st.markdown(f"**Overview:** {movie['Overview']}")
                else:
                    st.error(" Movie not found!")

elif page == " Browse by Genre":
    st.markdown(" Browse Movies by Genre")
    
    stats = recommender.get_statistics()
    top_genres = stats['genres'].head(15).index.tolist()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_genre = st.selectbox("Select a genre:", top_genres, index=0)
        num_movies = st.slider("Number of movies:", 5, 50, 20)
        
        if st.button(" Show Movies", type="primary"):
            genre_movies = recommender.get_genre_recommendations(selected_genre, num_movies)
            
            if len(genre_movies) > 0:
                st.success(f" Found {len(genre_movies)} {selected_genre} movies!")
                
                with col2:
                    avg_rating = genre_movies['IMDB_Rating'].mean()
                    st.metric("Average Rating", f"{avg_rating:.2f}/10")
                    st.metric("Total Movies", len(genre_movies))
                
                st.markdown("---")
                st.dataframe(
                    genre_movies[['Series_Title', 'Released_Year', 'IMDB_Rating', 'Genre']],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning(f"No {selected_genre} movies found!")
    
    with col2:
        st.markdown(" Genre Distribution")
        genre_data = pd.DataFrame({
            'Genre': stats['genres'].head(10).index,
            'Count': stats['genres'].head(10).values
        })
        fig = px.pie(genre_data, values='Count', names='Genre', hole=0.4)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

elif page == " Analytics & Stats":
    st.markdown(" Dataset Analytics & Model Performance")
    
    stats = recommender.get_statistics()
    
    # Key metrics
    st.markdown(" Dataset Overview")
    metric_cols = st.columns(4)
    
    with metric_cols[0]:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Total Movies</h4>
            <h2 style='color: #667eea;'>{stats['total_movies']}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[1]:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Avg Rating</h4>
            <h2 style='color: #667eea;'>{stats['avg_rating']:.2f}/10</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[2]:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Year Range</h4>
            <h2 style='color: #667eea;'>{stats['year_range']}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[3]:
        top_genre = stats['genres'].index[0]
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Top Genre</h4>
            <h2 style='color: #667eea;'>{top_genre}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Charts
    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown(" Genre Distribution")
        genre_df = pd.DataFrame({
            'Genre': stats['genres'].head(10).index,
            'Count': stats['genres'].head(10).values
        })
        fig1 = px.bar(genre_df, x='Count', y='Genre', orientation='h', color='Count')
        fig1.update_layout(showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
    
    with chart_col2:
        st.markdown(" Mood Distribution")
        mood_df = pd.DataFrame({
            'Mood': stats['mood_distribution'].index,
            'Count': stats['mood_distribution'].values
        })
        fig2 = px.pie(mood_df, values='Count', names='Mood')
        st.plotly_chart(fig2, use_container_width=True)
    
    # Rating distribution
    st.markdown(" Rating Distribution")
    fig3 = px.histogram(
        recommender.df,
        x='IMDB_Rating',
        nbins=30,
        title='Distribution of IMDB Ratings'
    )
    st.plotly_chart(fig3, use_container_width=True)

elif page == " ML Comparison":
    st.markdown(" ML Model Comparison")
    
    st.markdown("""
    Compare different emotion detection methods:
    - **Lexicon-based**: Rule-based using sentiment dictionaries
    - **ML-based**: Logistic Regression trained on labeled data
    - **Hybrid**: Ensemble approach combining both
    """)
    
    test_mood = st.text_area(
        "Enter test mood:",
        value="I'm feeling really anxious about my exams",
        height=100
    )
    
    if st.button(" Analyze with All Methods", type="primary"):
        detector = recommender.emotion_detector
        
        # Get predictions from all methods
        lexicon_result = detector.detect_emotion(test_mood, 'lexicon')
        ml_result = detector.detect_emotion(test_mood, 'ml')
        hybrid_result = detector.detect_emotion(test_mood, 'hybrid')
        
        # Display comparison
        st.markdown(" Comparison Results")
        
        comparison_data = pd.DataFrame({
            'Method': ['Lexicon-based', 'ML-based', 'Hybrid'],
            'Emotion': [lexicon_result['emotion'], ml_result['emotion'], hybrid_result['emotion']],
            'Sentiment': [lexicon_result['sentiment'], ml_result['sentiment'], hybrid_result['sentiment']],
            'Confidence': [lexicon_result['confidence'], ml_result['confidence'], hybrid_result['confidence']]
        })
        
        st.dataframe(comparison_data, use_container_width=True, hide_index=True)
        
        # Visualization
        fig = go.Figure(data=[
            go.Bar(name='Lexicon', x=['Sentiment', 'Confidence'], 
                   y=[lexicon_result['sentiment'], lexicon_result['confidence']]),
            go.Bar(name='ML', x=['Sentiment', 'Confidence'], 
                   y=[ml_result['sentiment'], ml_result['confidence']]),
            go.Bar(name='Hybrid', x=['Sentiment', 'Confidence'], 
                   y=[hybrid_result['sentiment'], hybrid_result['confidence']])
        ])
        fig.update_layout(barmode='group', title='Method Comparison')
        st.plotly_chart(fig, use_container_width=True)
        
        # Recommendation
        st.success(f"""
        **Recommended Method: {hybrid_result['dominant_method'].title()}**  
        The hybrid approach selected {hybrid_result['dominant_method']} based on confidence levels.
        """)

elif page == " History":
    st.markdown(" Your Recommendation History")
    
    # Query database for user history
    conn = sqlite3.connect(recommender.db_path)
    history_query = f"""
        SELECT eh.*, 
               GROUP_CONCAT(r.movie_title, ', ') as recommended_movies
        FROM emotion_history eh
        LEFT JOIN recommendations r ON eh.id = r.history_id
        WHERE eh.user_id = '{st.session_state.user_id}'
        GROUP BY eh.id
        ORDER BY eh.timestamp DESC
        LIMIT 20
    """
    history_df = pd.read_sql_query(history_query, conn)
    conn.close()
    
    if len(history_df) > 0:
        st.markdown(f"**Total Queries:** {len(history_df)}")
        
        for idx, row in history_df.iterrows():
            with st.expander(f"Query #{idx+1} - {row['timestamp']}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Your Mood:** {row['mood_input']}")
                    st.markdown(f"**Detected Emotion:** {row['detected_emotion'].title()}")
                    st.markdown(f"**Method:** {row['detection_method'].title()}")
                    if pd.notna(row['recommended_movies']):
                        st.markdown(f"**Top Recommendations:** {row['recommended_movies'][:100]}...")
                
                with col2:
                    sentiment_color = "green" if row['sentiment_score'] > 0 else "red" if row['sentiment_score'] < 0 else "gray"
                    st.markdown(f"**Sentiment:**")
                    st.markdown(f"<h2 style='color:{sentiment_color};'>{row['sentiment_score']:.3f}</h2>", 
                               unsafe_allow_html=True)
        
        # Sentiment trend
        st.markdown(" Your Mood Trend")
        fig = px.line(
            history_df,
            x='timestamp',
            y='sentiment_score',
            title='Sentiment Score Over Time',
            markers=True
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info(" No history yet. Start getting recommendations!")


