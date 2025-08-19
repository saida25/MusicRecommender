from surprise import Dataset, KNNBasic  
from surprise.model_selection import train_test_split  
import pandas as pd  
import joblib  

def train_model():  
    # Load data  
    df = pd.read_csv('../data/user_artists.dat', sep='\t')  
    
    # Convert to Surprise format  
    data = Dataset.load_from_df(df[['userID', 'artistID', 'weight']],  
                              reader=Reader(rating_scale=(1, 100)))  
    
    # Train-test split  
    trainset, testset = train_test_split(data, test_size=0.25)  
    
    # Model (user-based CF)  
    sim_options = {  
        'name': 'cosine',  
        'user_based': True  
    }  
    model = KNNBasic(sim_options=sim_options)  
    model.fit(trainset)  
    
    # Save model  
    joblib.dump(model, '../models/recommender.pkl')  

if __name__ == '__main__':  
    train_model()  