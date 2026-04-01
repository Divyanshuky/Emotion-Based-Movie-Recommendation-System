import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import re
import warnings
warnings.filterwarnings('ignore')


class SimpleSentimentAnalyzer:
    """
    Custom Sentiment Analyzer (VADER-inspired lexicon-based approach)
    """
    
    def __init__(self):
        self.positive_words = {
            'happy': 2.0, 'joy': 2.5, 'excited': 2.0, 'love': 2.5, 'great': 1.5,
            'excellent': 2.0, 'good': 1.5, 'amazing': 2.5, 'wonderful': 2.0,
            'fantastic': 2.0, 'best': 2.0, 'perfect': 2.0, 'beautiful': 1.5,
            'cheerful': 2.0, 'delighted': 2.0, 'glad': 1.5, 'pleased': 1.5,
            'relaxed': 1.5, 'calm': 1.5, 'peaceful': 1.5, 'energetic': 2.0,
            'motivated': 1.5, 'inspired': 2.0, 'hopeful': 1.5, 'optimistic': 1.5,
            'confident': 1.5, 'proud': 1.5, 'blessed': 2.0, 'grateful': 2.0,
            'fun': 1.5, 'amusing': 1.5, 'entertaining': 1.5, 'upbeat': 1.5,
            'bright': 1.0, 'content': 1.5, 'satisfied': 1.5, 'fine': 1.0
        }
        
        self.negative_words = {
            'sad': -2.0, 'depressed': -2.5, 'down': -1.5, 'unhappy': -2.0,
            'miserable': -2.5, 'terrible': -2.0, 'bad': -1.5, 'awful': -2.0,
            'horrible': -2.5, 'worst': -2.5, 'hate': -2.5, 'angry': -2.0,
            'frustrated': -1.5, 'upset': -2.0, 'disappointed': -1.5,
            'anxious': -2.0, 'worried': -1.5, 'stressed': -2.0, 'tired': -1.5,
            'exhausted': -2.0, 'bored': -1.5, 'lonely': -2.0, 'hopeless': -2.5,
            'lost': -1.5, 'confused': -1.0, 'overwhelmed': -2.0, 'scared': -2.0,
            'fearful': -2.0, 'nervous': -1.5, 'anxious': -2.0, 'gloomy': -1.5,
            'bleak': -2.0, 'dull': -1.0, 'dreary': -1.5, 'negative': -1.5,
            'pain': -2.0, 'hurt': -2.0, 'suffering': -2.5, 'sick': -1.5
        }
        
        self.emotion_categories = {
            'happy': ['happy', 'joy', 'excited', 'cheerful', 'delighted', 'glad'],
            'sad': ['sad', 'depressed', 'down', 'unhappy', 'miserable', 'gloomy'],
            'angry': ['angry', 'frustrated', 'upset', 'mad', 'furious'],
            'anxious': ['anxious', 'worried', 'stressed', 'nervous', 'overwhelmed'],
            'tired': ['tired', 'exhausted', 'weary', 'drained', 'fatigued'],
            'bored': ['bored', 'uninterested', 'dull', 'monotonous'],
            'lonely': ['lonely', 'isolated', 'alone', 'disconnected'],
            'calm': ['calm', 'peaceful', 'relaxed', 'serene', 'tranquil']
        }
    
    def analyze_sentiment(self, text):
        if not text or not isinstance(text, str):
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}
        
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        
        pos_score = 0.0
        neg_score = 0.0
        word_count = len(words)
        
        if word_count == 0:
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}
        
        for word in words:
            if word in self.positive_words:
                pos_score += self.positive_words[word]
            elif word in self.negative_words:
                neg_score += abs(self.negative_words[word])
        
        total_score = pos_score + neg_score
        
        if total_score > 0:
            pos_ratio = pos_score / total_score
            neg_ratio = neg_score / total_score
            neu_ratio = 0.0
        else:
            pos_ratio = 0.0
            neg_ratio = 0.0
            neu_ratio = 1.0
        
        compound = (pos_score - neg_score) / max(word_count, 1)
        compound = max(-1.0, min(1.0, compound))
        
        return {
            'compound': compound,
            'pos': pos_ratio,
            'neg': neg_ratio,
            'neu': neu_ratio
        }
    
    def detect_emotion_category(self, text):
        text = text.lower()
        words = set(re.findall(r'\b\w+\b', text))
        
        emotion_scores = {}
        for emotion, keywords in self.emotion_categories.items():
            score = sum(1 for keyword in keywords if keyword in words)
            if score > 0:
                emotion_scores[emotion] = score
        
        if emotion_scores:
            return max(emotion_scores.items(), key=lambda x: x[1])[0]
        return 'neutral'


class MLEmotionClassifier:
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.is_trained = False
        self.emotion_labels = ['happy', 'sad', 'angry', 'anxious', 'neutral']
    
    def train(self, training_data):
      
        if len(training_data) < 10:
            print("Warning: Insufficient training data")
            return False
        
        texts, labels = zip(*training_data)
        X = self.vectorizer.fit_transform(texts)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"ML Emotion Classifier trained with accuracy: {accuracy:.3f}")
        
        self.is_trained = True
        return True
    
    def predict_emotion(self, text):
        if not self.is_trained:
            return 'neutral', 0.5
        
        X = self.vectorizer.transform([text])
        emotion = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        confidence = max(probabilities)
        
        return emotion, confidence
    
    def create_synthetic_training_data(self):
        training_samples = [
            # Happy samples
            ("I'm feeling great and joyful", 'happy'),
            ("So excited and happy today", 'happy'),
            ("Everything is wonderful", 'happy'),
            ("I feel amazing and blessed", 'happy'),
            ("Life is good right now", 'happy'),
            
            # Sad samples
            ("I'm feeling really sad", 'sad'),
            ("So down and depressed", 'sad'),
            ("Everything feels hopeless", 'sad'),
            ("I feel terrible and lonely", 'sad'),
            ("Life is difficult", 'sad'),
            
            # Angry samples
            ("I'm so angry and frustrated", 'angry'),
            ("Really upset about this", 'angry'),
            ("This is making me furious", 'angry'),
            ("I'm mad and disappointed", 'angry'),
            ("So frustrated right now", 'angry'),
            
            # Anxious samples
            ("I'm worried and stressed", 'anxious'),
            ("Feeling anxious about everything", 'anxious'),
            ("So nervous and overwhelmed", 'anxious'),
            ("Stressed out and scared", 'anxious'),
            ("Anxiety is killing me", 'anxious'),
            
            # Neutral samples
            ("Just another day", 'neutral'),
            ("Nothing special happening", 'neutral'),
            ("Everything is normal", 'neutral'),
            ("It's okay I guess", 'neutral'),
            ("Things are fine", 'neutral'),
        ]
        
        return training_samples


class HybridEmotionDetector:
    
    def __init__(self):
        self.lexicon_analyzer = SimpleSentimentAnalyzer()
        self.ml_classifier = MLEmotionClassifier()
        
        # Train ML classifier with synthetic data
        training_data = self.ml_classifier.create_synthetic_training_data()
        self.ml_classifier.train(training_data)
    
    def detect_emotion(self, text, method='hybrid'):
        
        if method == 'lexicon':
            sentiment = self.lexicon_analyzer.analyze_sentiment(text)
            emotion = self.lexicon_analyzer.detect_emotion_category(text)
            return {
                'emotion': emotion,
                'sentiment': sentiment['compound'],
                'method': 'lexicon',
                'confidence': abs(sentiment['compound'])
            }
        
        elif method == 'ml':
            emotion, confidence = self.ml_classifier.predict_emotion(text)
            sentiment_score = 0.5 if emotion == 'happy' else -0.5 if emotion in ['sad', 'angry', 'anxious'] else 0.0
            return {
                'emotion': emotion,
                'sentiment': sentiment_score,
                'method': 'ml',
                'confidence': confidence
            }
        
        else:  
            lexicon_result = self.detect_emotion(text, 'lexicon')
            ml_result = self.detect_emotion(text, 'ml')
            
            if ml_result['confidence'] > 0.6:
                final_emotion = ml_result['emotion']
                final_sentiment = ml_result['sentiment']
                dominant_method = 'ml'
            else:
                final_emotion = lexicon_result['emotion']
                final_sentiment = lexicon_result['sentiment']
                dominant_method = 'lexicon'
            
            return {
                'emotion': final_emotion,
                'sentiment': final_sentiment,
                'method': 'hybrid',
                'dominant_method': dominant_method,
                'lexicon_emotion': lexicon_result['emotion'],
                'ml_emotion': ml_result['emotion'],
                'confidence': max(lexicon_result['confidence'], ml_result['confidence'])
            }


class MoodTransitionEngine:
    """
    Handles mood transitions for progressive recommendations
    """
    
    def __init__(self):
        self.transition_paths = {
            'sad': ['comforting', 'hopeful', 'uplifting'],
            'angry': ['calming', 'neutral', 'positive'],
            'anxious': ['relaxing', 'comforting', 'positive'],
            'tired': ['light', 'energizing', 'uplifting'],
            'bored': ['interesting', 'engaging', 'exciting'],
            'lonely': ['heartwarming', 'uplifting', 'happy'],
            'happy': ['joyful', 'exciting', 'happy'],
            'neutral': ['positive', 'uplifting', 'happy']
        }
    
    def get_transition_strategy(self, current_emotion, stage=0):
        """
        Get recommendation strategy based on emotion and transition stage
        stage: 0 (initial), 1 (intermediate), 2 (final)
        """
        if current_emotion not in self.transition_paths:
            current_emotion = 'neutral'
        
        path = self.transition_paths[current_emotion]
        stage = min(stage, len(path) - 1)
        
        target_mood = path[stage]
        
        mood_genre_map = {
            'comforting': ['Drama', 'Family', 'Romance'],
            'hopeful': ['Drama', 'Biography', 'Adventure'],
            'uplifting': ['Comedy', 'Animation', 'Family', 'Musical'],
            'calming': ['Drama', 'Documentary', 'Romance'],
            'neutral': ['Drama', 'Thriller', 'Mystery'],
            'positive': ['Comedy', 'Adventure', 'Animation'],
            'relaxing': ['Romance', 'Drama', 'Documentary'],
            'light': ['Comedy', 'Animation', 'Family'],
            'energizing': ['Action', 'Adventure', 'Sci-Fi'],
            'interesting': ['Thriller', 'Mystery', 'Sci-Fi'],
            'engaging': ['Action', 'Thriller', 'Adventure'],
            'exciting': ['Action', 'Adventure', 'Sci-Fi'],
            'heartwarming': ['Family', 'Animation', 'Romance'],
            'joyful': ['Comedy', 'Musical', 'Animation'],
            'happy': ['Comedy', 'Adventure', 'Family']
        }
        
        preferred_genres = mood_genre_map.get(target_mood, ['Drama', 'Comedy'])
        
        return {
            'stage': stage,
            'target_mood': target_mood,
            'preferred_genres': preferred_genres,
            'transition_complete': stage == len(path) - 1
        }


class RecommendationEvaluator:
    
    def __init__(self):
        self.metrics_history = []
    
    def precision_at_k(self, recommended_ids, relevant_ids, k=10):
        """Calculate Precision@K"""
        if k == 0 or len(recommended_ids) == 0:
            return 0.0
        
        recommended_k = recommended_ids[:k]
        relevant_set = set(relevant_ids)
        
        hits = sum(1 for item in recommended_k if item in relevant_set)
        return hits / k
    
    def recall_at_k(self, recommended_ids, relevant_ids, k=10):
        """Calculate Recall@K"""
        if len(relevant_ids) == 0:
            return 0.0
        
        recommended_k = recommended_ids[:k]
        relevant_set = set(relevant_ids)
        
        hits = sum(1 for item in recommended_k if item in relevant_set)
        return hits / len(relevant_ids)
    
    def diversity_score(self, recommendations_df):
        if len(recommendations_df) == 0:
            return 0.0
        
        all_genres = []
        for genres in recommendations_df['Genre']:
            if pd.notna(genres):
                all_genres.extend(genres.split(', '))
        
        unique_genres = len(set(all_genres))
        total_genres = len(all_genres)
        
        return unique_genres / total_genres if total_genres > 0 else 0.0
    
    def calculate_user_satisfaction(self, feedback_data):
        if len(feedback_data) == 0:
            return 0.0
        
        positive = sum(1 for f in feedback_data if f['liked'])
        total = len(feedback_data)
        
        return positive / total if total > 0 else 0.0
    
    def evaluate_recommendations(self, recommendations_df, ground_truth_ids=None):
        metrics = {
            'diversity': self.diversity_score(recommendations_df),
            'avg_rating': recommendations_df['IMDB_Rating'].mean() if len(recommendations_df) > 0 else 0.0,
            'count': len(recommendations_df)
        }
        
        if ground_truth_ids:
            recommended_ids = recommendations_df.index.tolist()
            metrics['precision@5'] = self.precision_at_k(recommended_ids, ground_truth_ids, k=5)
            metrics['precision@10'] = self.precision_at_k(recommended_ids, ground_truth_ids, k=10)
            metrics['recall@5'] = self.recall_at_k(recommended_ids, ground_truth_ids, k=5)
            metrics['recall@10'] = self.recall_at_k(recommended_ids, ground_truth_ids, k=10)
        
        self.metrics_history.append(metrics)
        return metrics


class MovieRecommendationSystem:
    
    def __init__(self, data_path, db_path='movie_recommender.db'):
        self.df = None
        self.db_path = db_path
        self.emotion_detector = HybridEmotionDetector()
        self.mood_transition = MoodTransitionEngine()
        self.evaluator = RecommendationEvaluator()
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.scaler = MinMaxScaler()
        
        self.load_data(data_path)
        self.preprocess_data()
        self.init_database()
        
    def load_data(self, data_path):
        """Load IMDB dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(data_path)
        print(f"Loaded {len(self.df)} movies")
        
    def preprocess_data(self):
        print("\nPreprocessing data...")
        
        # Handle missing values
        self.df['Overview'] = self.df['Overview'].fillna('')
        self.df['Genre'] = self.df['Genre'].fillna('')
        self.df['Director'] = self.df['Director'].fillna('')
        
        # Clean runtime
        self.df['Runtime_minutes'] = self.df['Runtime'].str.extract(r'(\d+)').astype(float)
        
        # Analyze movie overview sentiment
        print("Analyzing movie sentiments...")
        sentiment_results = []
        for overview in self.df['Overview']:
            result = self.emotion_detector.lexicon_analyzer.analyze_sentiment(overview)
            sentiment_results.append(result['compound'])
        
        self.df['sentiment_compound'] = sentiment_results
        
        # Categorize movies by mood
        self.df['mood_category'] = self.df['sentiment_compound'].apply(
            self._categorize_mood
        )
        
        # Create combined features for content-based filtering
        self.df['combined_features'] = (
            self.df['Genre'] + ' ' + 
            self.df['Overview'] + ' ' + 
            self.df['Director']
        )
        
        # Create TF-IDF matrix for content similarity
        print("Creating TF-IDF matrix for content-based filtering...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english'
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.df['combined_features']
        )
        
        print("Preprocessing complete!\n")
    
    def _categorize_mood(self, compound_score):
        """Categorize movie mood based on sentiment"""
        if compound_score >= 0.5:
            return 'very_positive'
        elif compound_score >= 0.1:
            return 'positive'
        elif compound_score >= -0.1:
            return 'neutral'
        elif compound_score >= -0.5:
            return 'negative'
        else:
            return 'very_negative'
    
    def init_database(self):
        """Initialize SQLite database for user data"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # User emotion history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS emotion_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                mood_input TEXT,
                detected_emotion TEXT,
                sentiment_score REAL,
                detection_method TEXT
            )
        ''')
        
        # Recommended movies table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER,
                movie_title TEXT,
                movie_index INTEGER,
                rank_position INTEGER,
                composite_score REAL,
                FOREIGN KEY (history_id) REFERENCES emotion_history(id)
            )
        ''')
        
        # User feedback table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                movie_title TEXT,
                movie_index INTEGER,
                liked BOOLEAN,
                rating REAL,
                watched BOOLEAN,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        print("Database initialized successfully\n")
    
    def save_emotion_history(self, user_id, mood_input, emotion_result):
        """Save user emotion to database"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO emotion_history (user_id, mood_input, detected_emotion, sentiment_score, detection_method)
            VALUES (?, ?, ?, ?, ?)
        ''', (user_id, mood_input, emotion_result['emotion'], 
              emotion_result['sentiment'], emotion_result['method']))
        
        history_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return history_id
    
    def save_recommendations(self, history_id, recommendations):
        """Save recommendations to database"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for rank, (idx, movie) in enumerate(recommendations.iterrows(), 1):
            cursor.execute('''
                INSERT INTO recommendations (history_id, movie_title, movie_index, rank_position, composite_score)
                VALUES (?, ?, ?, ?, ?)
            ''', (history_id, movie['Series_Title'], idx, rank, movie.get('composite_score', 0.0)))
        
        conn.commit()
        conn.close()
    
    def save_user_feedback(self, user_id, movie_title, movie_index, liked=None, rating=None, watched=False):
        """Save user feedback"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO user_feedback (user_id, movie_title, movie_index, liked, rating, watched)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, movie_title, movie_index, liked, rating, watched))
        
        conn.commit()
        conn.close()
    
    def get_user_feedback_summary(self, user_id):
        """Get user's feedback summary"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        query = f'''
            SELECT movie_title, liked, rating, watched, timestamp
            FROM user_feedback
            WHERE user_id = '{user_id}'
            ORDER BY timestamp DESC
        '''
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        return df
    
    def get_personalized_adjustments(self, user_id):
        feedback = self.get_user_feedback_summary(user_id)
        
        if len(feedback) == 0:
            return {'boost_factor': 1.0, 'preferred_genres': []}
        
        # Calculate user preferences
        liked_movies = feedback[feedback['liked'] == True]['movie_title'].tolist()
        
        # Extract genres from liked movies
        preferred_genres = []
        for title in liked_movies:
            movie_data = self.df[self.df['Series_Title'] == title]
            if len(movie_data) > 0:
                genres = movie_data.iloc[0]['Genre']
                if pd.notna(genres):
                    preferred_genres.extend(genres.split(', '))
        
        # Count genre frequencies
        genre_counts = pd.Series(preferred_genres).value_counts()
        top_genres = genre_counts.head(3).index.tolist() if len(genre_counts) > 0 else []
        
        # Calculate boost factor based on satisfaction
        satisfaction = len(feedback[feedback['liked'] == True]) / len(feedback) if len(feedback) > 0 else 0.5
        boost_factor = 0.8 + (satisfaction * 0.4)  # Range: 0.8 to 1.2
        
        return {
            'boost_factor': boost_factor,
            'preferred_genres': top_genres,
            'total_feedback': len(feedback)
        }
    
    def get_content_similarity_scores(self, movie_idx, top_k=100):
        """Get content similarity scores for a movie"""
        cosine_similarities = cosine_similarity(
            self.tfidf_matrix[movie_idx:movie_idx+1],
            self.tfidf_matrix
        ).flatten()
        
        # Get top similar movies (excluding itself)
        similar_indices = cosine_similarities.argsort()[-top_k-1:-1][::-1]
        similar_scores = cosine_similarities[similar_indices]
        
        return similar_indices, similar_scores
    
    def get_hybrid_recommendations(self, user_mood, user_id='default', num_recommendations=10, 
                                   transition_stage=0, detection_method='hybrid'):

        print(f"\nAnalyzing emotion: '{user_mood}'")
        
        # Detect emotion using hybrid approach
        emotion_result = self.emotion_detector.detect_emotion(user_mood, method=detection_method)
        
        print(f"Detected emotion: {emotion_result['emotion']}")
        print(f"Sentiment score: {emotion_result['sentiment']:.3f}")
        print(f"Detection method: {emotion_result['method']}")
        if 'dominant_method' in emotion_result:
            print(f"Dominant method: {emotion_result['dominant_method']}")
        
        # Save emotion history
        history_id = self.save_emotion_history(user_id, user_mood, emotion_result)
        
        # Get mood transition strategy
        transition_strategy = self.mood_transition.get_transition_strategy(
            emotion_result['emotion'], 
            transition_stage
        )
        
        print(f"\n💡 Transition Strategy (Stage {transition_strategy['stage']}): {transition_strategy['target_mood']}")
        print(f"Preferred genres: {', '.join(transition_strategy['preferred_genres'])}")
        
        # Get personalized adjustments from user feedback
        user_prefs = self.get_personalized_adjustments(user_id)
        
        # Determine target movie moods based on user emotion
        sentiment = emotion_result['sentiment']
        if sentiment < -0.3:
            target_moods = ['positive', 'very_positive']
        elif sentiment < 0:
            target_moods = ['positive', 'very_positive', 'neutral']
        elif sentiment < 0.3:
            target_moods = ['positive', 'very_positive']
        else:
            target_moods = ['very_positive', 'positive']
        
        # Filter movies by target mood
        mood_filtered = self.df[self.df['mood_category'].isin(target_moods)].copy()
        
        if len(mood_filtered) == 0:
            print("⚠️ Cold start: No mood-filtered movies. Using top-rated movies.")
            mood_filtered = self.df.nlargest(50, 'IMDB_Rating').copy()
        
        # Calculate genre match score (transition + user preferences)
        def calculate_genre_score(genres):
            if pd.isna(genres):
                return 0.0
            
            score = 0.0
            genre_list = genres.split(', ')
            
            # Transition-based genre matching
            for genre in transition_strategy['preferred_genres']:
                if genre in genre_list:
                    score += 2.0
            
            # User preference-based genre matching
            for genre in user_prefs['preferred_genres']:
                if genre in genre_list:
                    score += 1.5
            
            return score
        
        mood_filtered['genre_score'] = mood_filtered['Genre'].apply(calculate_genre_score)
        
        # Calculate content diversity bonus
        mood_filtered['diversity_bonus'] = mood_filtered.apply(
            lambda row: len(row['Genre'].split(', ')) * 0.5 if pd.notna(row['Genre']) else 0,
            axis=1
        )
        
        # Calculate composite score (weighted combination)
        mood_filtered['composite_score'] = (
            mood_filtered['IMDB_Rating'] * 0.35 +
            mood_filtered['sentiment_compound'] * 20 * 0.25 +
            mood_filtered['genre_score'] * 0.30 +
            mood_filtered['diversity_bonus'] * 0.10
        ) * user_prefs['boost_factor']
        
        # Get top recommendations
        recommendations = mood_filtered.nlargest(num_recommendations, 'composite_score')
        
        # Save recommendations to database
        self.save_recommendations(history_id, recommendations)
        
        # Generate explanations
        recommendations = self._add_explanations(recommendations, emotion_result, transition_strategy)
        
        # Evaluate recommendations
        metrics = self.evaluator.evaluate_recommendations(recommendations)
        print(f"\n📊 Recommendation Metrics:")
        print(f"   Diversity: {metrics['diversity']:.3f}")
        print(f"   Average Rating: {metrics['avg_rating']:.2f}")
        
        return recommendations, emotion_result, metrics
    
    def _add_explanations(self, recommendations, emotion_result, transition_strategy):
        """Add XAI explanations to recommendations"""
        explanations = []
        
        for idx, movie in recommendations.iterrows():
            reason_parts = []
            
            # Emotion-based reason
            if emotion_result['emotion'] in ['sad', 'anxious', 'tired', 'lonely']:
                reason_parts.append(f"you felt {emotion_result['emotion']}")
            else:
                reason_parts.append(f"your current mood is {emotion_result['emotion']}")
            
            # Mood transition reason
            reason_parts.append(f"this movie is {transition_strategy['target_mood']}")
            
            # Rating reason
            if movie['IMDB_Rating'] >= 8.5:
                reason_parts.append("highly rated")
            elif movie['IMDB_Rating'] >= 8.0:
                reason_parts.append("well-rated")
            
            # Genre reason
            genres = movie['Genre'].split(', ') if pd.notna(movie['Genre']) else []
            matching_genres = [g for g in genres if g in transition_strategy['preferred_genres']]
            if matching_genres:
                reason_parts.append(f"features {matching_genres[0]}")
            
            explanation = f"Recommended because {', '.join(reason_parts)}."
            explanations.append(explanation)
        
        recommendations = recommendations.copy()
        recommendations['explanation'] = explanations
        
        return recommendations
    
    def get_similar_movies(self, movie_title, num_recommendations=10):
        try:
            idx = self.df[self.df['Series_Title'].str.lower() == movie_title.lower()].index[0]
            
            similar_indices, similarity_scores = self.get_content_similarity_scores(idx, top_k=num_recommendations)
            
            recommendations = self.df.iloc[similar_indices].copy()
            recommendations['similarity_score'] = similarity_scores
            
            return recommendations[['Series_Title', 'Released_Year', 'Genre', 'IMDB_Rating', 
                                   'Overview', 'similarity_score']]
        except IndexError:
            print(f"Movie '{movie_title}' not found in database.")
            return None
    
    def get_genre_recommendations(self, genre, num_recommendations=10):
        genre_movies = self.df[self.df['Genre'].str.contains(genre, case=False, na=False)]
        return genre_movies.nlargest(num_recommendations, 'IMDB_Rating')[
            ['Series_Title', 'Released_Year', 'Genre', 'IMDB_Rating', 'Overview']
        ]
    
    def get_cold_start_recommendations(self, num_recommendations=10):
        print("\n💡 Cold Start: No user input. Recommending top-rated movies.")
        
        # Get top-rated movies with genre diversity
        top_movies = self.df.nlargest(50, 'IMDB_Rating').copy()
        
        # Calculate diversity score
        top_movies['diversity_score'] = top_movies.apply(
            lambda row: len(row['Genre'].split(', ')) if pd.notna(row['Genre']) else 0,
            axis=1
        )
        
        # Balance between rating and diversity
        top_movies['cold_start_score'] = (
            top_movies['IMDB_Rating'] * 0.7 +
            top_movies['diversity_score'] * 0.3
        )
        
        recommendations = top_movies.nlargest(num_recommendations, 'cold_start_score')
        
        return recommendations[['Series_Title', 'Released_Year', 'Genre', 'IMDB_Rating', 'Overview']]
    
    def get_statistics(self):
        stats = {
            'total_movies': len(self.df),
            'genres': self.df['Genre'].str.split(', ').explode().value_counts().head(10),
            'avg_rating': self.df['IMDB_Rating'].mean(),
            'top_directors': self.df['Director'].value_counts().head(10),
            'mood_distribution': self.df['mood_category'].value_counts(),
            'year_range': f"{self.df['Released_Year'].min()} - {self.df['Released_Year'].max()}"
        }
        return stats
