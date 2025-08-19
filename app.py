from flask import Flask, request, jsonify  
from recommender.predict import MusicRecommender  

app = Flask(__name__)  
recommender = MusicRecommender()  

@app.route('/recommend', methods=['POST'])  
def recommend():  
    user_id = request.json.get('user_id')  
    n = request.json.get('n', 5)  
    return jsonify(recommender.recommend(user_id, n))  

if __name__ == '__main__':  
    app.run(debug=True)  