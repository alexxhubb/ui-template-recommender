# UI Template Recommender

An AI-powered application that recommends UI templates based on user requirements. The app uses natural language processing and machine learning to understand user needs and suggest the most relevant UI templates.

## Features

- Natural language search for UI templates
- Category-based filtering
- Synonym recognition for better matches
- Visual display of UI templates
- Similarity scoring
- Adjustable number of recommendations
- Customizable grid layout

## Technologies Used

- Python 3.x
- Streamlit
- scikit-learn
- NLTK
- Pillow
- pandas
- numpy

## Local Development

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Deployment

The app is deployed on Streamlit Cloud and can be accessed at: [Add your Streamlit Cloud URL here]

## Model

The recommendation system uses:
- TF-IDF vectorization for text processing
- Cosine similarity for matching
- WordNet for synonym expansion
- Custom feature extraction for UI categories

## Project Structure

```
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── packages.txt        # System dependencies
├── README.md          # Project documentation
├── data/              # UI template images
└── final_smart_ui_recommender.joblib  # Trained model
```
