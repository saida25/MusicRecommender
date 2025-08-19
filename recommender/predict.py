import joblib  
import pandas as pd  

class MusicRecommender:  
    def __init__(self, model_path='../models/recommender.pkl'):  
        self.model = joblib.load(model_path)  
        self.artists = pd.read_csv('../data/artists.dat', sep='\t')  
    
    def recommend(self, user_id, n=5):  
        # Get all artist IDs  
        all_artists = self.artists['artistID'].unique()  
        
        # Predict ratings  
        predictions = []  
        for artist in all_artists:  
            pred = self.model.predict(user_id, artist)  
            predictions.append((artist, pred.est))  
        
        # Get top N  
        top = sorted(predictions, key=lambda x: x[1], reverse=True)[:n]  
        return [self._get_artist_name(a[0]) for a in top]  
    
    def _get_artist_name(self, artist_id):  
        return self.artists[self.artists['artistID'] == artist_id]['name'].values[0]  

# Example usage  
if __name__ == '__main__':  
    recommender = MusicRecommender()  
    print(recommender.recommend(user_id=2))  # Sample user  