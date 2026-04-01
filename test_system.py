"""
Testing Module for Movie Recommendation System
Tests various components and validates functionality
"""

import pandas as pd
import numpy as np
from movie_recommender import MovieRecommendationSystem, SimpleSentimentAnalyzer


class TestMovieRecommender:
    """Test suite for the movie recommendation system"""
    
    def __init__(self):
        self.recommender = None
        self.sentiment_analyzer = SimpleSentimentAnalyzer()
        self.test_results = []
    
    def run_all_tests(self):
        """Run all test cases"""
        print("=" * 80)
        print(" " * 25 + "RUNNING TEST SUITE")
        print("=" * 80)
        
        self.test_sentiment_analyzer()
        self.test_data_loading()
        self.test_mood_recommendations()
        self.test_similar_movies()
        self.test_genre_filtering()
        self.test_edge_cases()
        
        self.print_test_summary()
    
    def test_sentiment_analyzer(self):
        """Test sentiment analysis functionality"""
        print("\n" + "-" * 80)
        print("TEST 1: Sentiment Analyzer")
        print("-" * 80)
        
        test_cases = [
            ("I'm very happy and excited!", "positive"),
            ("I'm feeling sad and depressed", "negative"),
            ("This is neutral text", "neutral"),
            ("I'm so anxious and worried", "negative"),
            ("", "neutral")
        ]
        
        passed = 0
        for text, expected_type in test_cases:
            result = self.sentiment_analyzer.analyze_sentiment(text)
            compound = result['compound']
            
            if expected_type == "positive" and compound > 0.1:
                status = " PASS"
                passed += 1
            elif expected_type == "negative" and compound < -0.1:
                status = " PASS"
                passed += 1
            elif expected_type == "neutral" and abs(compound) <= 0.1:
                status = " PASS"
                passed += 1
            else:
                status = " FAIL"
            
            print(f"{status}: '{text[:40]}...' -> Score: {compound:.3f}")
        
        self.test_results.append(("Sentiment Analyzer", passed, len(test_cases)))
    
    def test_data_loading(self):
        """Test data loading and preprocessing"""
        print("\n" + "-" * 80)
        print("TEST 2: Data Loading and Preprocessing")
        print("-" * 80)
        
        try:
            self.recommender = MovieRecommendationSystem('imdb_top_1000.csv')
            
            # Check if data loaded
            assert self.recommender.df is not None, "Data not loaded"
            print(" PASS: Data loaded successfully")
            
            # Check required columns
            required_cols = ['Series_Title', 'IMDB_Rating', 'Genre', 'Overview']
            assert all(col in self.recommender.df.columns for col in required_cols), "Missing columns"
            print(" PASS: All required columns present")
            
            # Check sentiment analysis
            assert 'sentiment_compound' in self.recommender.df.columns, "Sentiment not analyzed"
            print(" PASS: Sentiment analysis completed")
            
            # Check TF-IDF matrix
            assert self.recommender.tfidf_matrix is not None, "TF-IDF matrix not created"
            print(" PASS: TF-IDF matrix created")
            
            self.test_results.append(("Data Loading", 4, 4))
        except Exception as e:
            print(f" FAIL: {str(e)}")
            self.test_results.append(("Data Loading", 0, 4))
    
    def test_mood_recommendations(self):
        """Test mood-based recommendations"""
        print("\n" + "-" * 80)
        print("TEST 3: Mood-Based Recommendations")
        print("-" * 80)
        
        if self.recommender is None:
            print(" SKIP: Recommender not initialized")
            return
        
        test_moods = [
            "I'm feeling very sad",
            "I'm stressed and anxious",
            "I'm so happy and excited!",
            "I'm bored"
        ]
        
        passed = 0
        for mood in test_moods:
            try:
                recs = self.recommender.get_mood_based_recommendations(mood, num_recommendations=5)
                
                # Check if recommendations returned
                assert len(recs) > 0, "No recommendations returned"
                
                # Check if all required columns present
                assert 'Series_Title' in recs.columns, "Missing movie title"
                assert 'IMDB_Rating' in recs.columns, "Missing rating"
                
                print(f" PASS: Got {len(recs)} recommendations for '{mood[:40]}...'")
                passed += 1
            except Exception as e:
                print(f" FAIL: {str(e)} for '{mood[:40]}...'")
        
        self.test_results.append(("Mood Recommendations", passed, len(test_moods)))
    
    def test_similar_movies(self):
        """Test similar movie recommendations"""
        print("\n" + "-" * 80)
        print("TEST 4: Similar Movie Recommendations")
        print("-" * 80)
        
        if self.recommender is None:
            print(" SKIP: Recommender not initialized")
            return
        
        test_movies = [
            "The Shawshank Redemption",
            "Inception",
            "The Dark Knight"
        ]
        
        passed = 0
        for movie in test_movies:
            try:
                similar = self.recommender.get_similar_movies(movie, num_recommendations=5)
                
                if similar is not None and len(similar) > 0:
                    print(f" PASS: Found {len(similar)} similar movies to '{movie}'")
                    passed += 1
                else:
                    print(f" FAIL: No similar movies found for '{movie}'")
            except Exception as e:
                print(f" FAIL: {str(e)} for '{movie}'")
        
        self.test_results.append(("Similar Movies", passed, len(test_movies)))
    
    def test_genre_filtering(self):
        """Test genre-based filtering"""
        print("\n" + "-" * 80)
        print("TEST 5: Genre Filtering")
        print("-" * 80)
        
        if self.recommender is None:
            print(" SKIP: Recommender not initialized")
            return
        
        test_genres = ["Drama", "Comedy", "Action", "Sci-Fi"]
        
        passed = 0
        for genre in test_genres:
            try:
                genre_recs = self.recommender.get_genre_recommendations(genre, num_recommendations=5)
                
                if len(genre_recs) > 0:
                    # Verify all movies contain the genre
                    has_genre = genre_recs['Genre'].str.contains(genre, case=False, na=False).all()
                    if has_genre:
                        print(f" PASS: Found {len(genre_recs)} {genre} movies")
                        passed += 1
                    else:
                        print(f" FAIL: Not all movies are {genre}")
                else:
                    print(f" FAIL: No {genre} movies found")
            except Exception as e:
                print(f" FAIL: {str(e)} for genre '{genre}'")
        
        self.test_results.append(("Genre Filtering", passed, len(test_genres)))
    
    def test_edge_cases(self):
        """Test edge cases and error handling"""
        print("\n" + "-" * 80)
        print("TEST 6: Edge Cases and Error Handling")
        print("-" * 80)
        
        if self.recommender is None:
            print(" SKIP: Recommender not initialized")
            return
        
        passed = 0
        total = 0
        
        # Test 1: Empty mood string
        total += 1
        try:
            recs = self.recommender.get_mood_based_recommendations("", num_recommendations=5)
            print(" PASS: Handled empty mood string")
            passed += 1
        except:
            print(" FAIL: Could not handle empty mood string")
        
        # Test 2: Non-existent movie
        total += 1
        try:
            similar = self.recommender.get_similar_movies("NonExistentMovie12345", num_recommendations=5)
            if similar is None:
                print(" PASS: Handled non-existent movie gracefully")
                passed += 1
            else:
                print(" FAIL: Should return None for non-existent movie")
        except:
            print(" PASS: Handled non-existent movie with exception")
            passed += 1
        
        # Test 3: Invalid genre
        total += 1
        try:
            genre_recs = self.recommender.get_genre_recommendations("InvalidGenreXYZ", num_recommendations=5)
            print(f" PASS: Handled invalid genre (returned {len(genre_recs)} movies)")
            passed += 1
        except:
            print(" FAIL: Could not handle invalid genre")
        
        # Test 4: Very long mood text
        total += 1
        try:
            long_text = "I'm feeling " + "very " * 100 + "sad"
            recs = self.recommender.get_mood_based_recommendations(long_text, num_recommendations=5)
            print(" PASS: Handled very long mood text")
            passed += 1
        except:
            print(" FAIL: Could not handle long mood text")
        
        self.test_results.append(("Edge Cases", passed, total))
    
    def print_test_summary(self):
        """Print test summary"""
        print("\n" + "=" * 80)
        print(" " * 30 + "TEST SUMMARY")
        print("=" * 80)
        
        total_passed = 0
        total_tests = 0
        
        for test_name, passed, total in self.test_results:
            percentage = (passed / total * 100) if total > 0 else 0
            status = "PASS" if passed == total else "⚠️" if passed > 0 else "FAIL"
            print(f"{status} {test_name:30s}: {passed:2d}/{total:2d} ({percentage:5.1f}%)")
            total_passed += passed
            total_tests += total
        
        print("=" * 80)
        overall_percentage = (total_passed / total_tests * 100) if total_tests > 0 else 0
        print(f"\nOVERALL: {total_passed}/{total_tests} tests passed ({overall_percentage:.1f}%)")
        
        if overall_percentage >= 90:
            print("\n EXCELLENT! System is working great!")
        elif overall_percentage >= 70:
            print("\n GOOD! System is mostly functional.")
        elif overall_percentage >= 50:
            print("\n  WARNING! Some issues detected.")
        else:
            print("\n CRITICAL! Major issues found.")
        
        print("=" * 80 + "\n")


def main():
    """Run the test suite"""
    tester = TestMovieRecommender()
    tester.run_all_tests()


if __name__ == "__main__":
    main()
