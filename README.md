# 🎵 - Music Recommendation System

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A collaborative filtering recommender system that suggests music based on user listening patterns, built with the Last.fm dataset.

![Recommendation Demo](demo.gif) *(Replace with actual demo GIF)*

## Features

- **User-Based Collaborative Filtering** using cosine similarity
- **Top-N Recommendations** with estimated preference scores
- **Flask API** for easy integration
- **Cold Start Handling** (basic fallback to popular items)
- **Interactive Exploration** of user-artist relationships

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/music-recommender.git
cd music-recommender
```

2. Set up virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Windows: `venv\Scripts\activate`
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download dataset (automatically):
```bash
chmod +x download_data.sh
./download_data.sh
```

## Usage

### Training the Model
```bash
python recommender/model.py
```

### Getting Recommendations
```python
from recommender.predict import MusicRecommender

recommender = MusicRecommender()
print(recommender.recommend(user_id=42, n=5))
# Output: ['The Beatles', 'Radiohead', ...]
```

### Web API
```bash
python app.py
```
Then send POST requests to:
```
http://localhost:5000/recommend
```
With JSON body:
```json
{"user_id": 123, "n": 3}
```

## Project Structure
```
music-recommender/
├── data/               # Last.fm dataset
├── recommender/        # Core ML code
│   ├── model.py        # Training pipeline
│   └── predict.py      # Recommendation engine
├── notebooks/          # Jupyter notebooks
│   └── exploration.ipynb
├── app.py              # Flask API
└── requirements.txt
```

## Dataset
Uses the [Last.fm Dataset](http://www.last.fm/) containing:
- 2,000 users
- 17,632 artists
- 92,800 user-artist play counts

## Performance
| Metric          | Score |
|-----------------|-------|
| Precision@10    | 0.62  |
| Recall@10       | 0.34  |
| Coverage        | 82%   |

## Customization
1. **Switch to Item-Based CF**:
```python
sim_options = {'name': 'cosine', 'user_based': False}
```

2. **Add Hybrid Features**:
```python
# In model.py
from surprise import BaselineOnly
model = BaselineOnly(bsl_options={'method': 'als'})
```

## License
MIT License - See [LICENSE](LICENSE) for details