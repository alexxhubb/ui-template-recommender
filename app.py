import streamlit as st
import joblib
import json
from PIL import Image
import os
import re
import nltk
from nltk.corpus import wordnet
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')

# Helper functions
def preprocess_text(text):
    """Preprocess text by converting to lowercase, removing special characters"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_wordnet_pos(word):
    """Map POS tag to first character lemmatize() accepts"""
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ,
                "N": wordnet.NOUN,
                "V": wordnet.VERB,
                "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def get_synonyms(word):
    """Get synonyms for a word using WordNet"""
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name().lower())
    return list(synonyms)

def expand_query_with_synonyms(query):
    """Expand query with synonyms for better matching"""
    words = query.split()
    expanded_words = []
    
    for word in words:
        expanded_words.append(word)
        synonyms = get_synonyms(word)
        expanded_words.extend(synonyms)
    
    return ' '.join(set(expanded_words))

# Load the trained model
class SmartUIRecommender:
    def __init__(self):
        self.tfidf = None
        self.mlb = None
        self.feature_matrix = None
        self.templates_df = None
    
    def get_recommendations(self, user_requirement, n_recommendations=6):
        """Get UI template recommendations"""
        # Preprocess and expand query
        processed_query = preprocess_text(user_requirement)
        expanded_query = expand_query_with_synonyms(processed_query)
        
        # Transform query
        query_vector = self.tfidf.transform([expanded_query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_vector, self.feature_matrix)
        
        # Get top recommendations
        top_indices = similarities[0].argsort()[-n_recommendations:][::-1]
        
        recommendations = []
        for idx in top_indices:
            template = self.templates_df.iloc[idx]
            recommendations.append({
                'category': template['category'],
                'template_name': template['template_name'],
                'path': template['path'],
                'similarity_score': similarities[0][idx]
            })
        
        return recommendations
    
    @classmethod
    def load_model(cls, model_path='final_smart_ui_recommender'):
        model = cls()
        model_data = joblib.load(f"{model_path}.joblib")
        
        model.tfidf = model_data['tfidf']
        model.mlb = model_data['mlb']
        model.feature_matrix = model_data['feature_matrix']
        model.templates_df = model_data['templates_df']
        
        return model

# Load categories
with open('final_smart_ui_recommender_categories.json', 'r') as f:
    categories = json.load(f)

# Set up the Streamlit page
st.set_page_config(
    page_title="UI Template Recommender",
    page_icon="🎨",
    layout="wide"
)

# Add title and description
st.title("🎨 Smart UI Template Recommender")
st.markdown("""
This app helps you find the perfect UI template based on your requirements.
Simply describe what you're looking for, and we'll show you the best matches!
""")

# Create sidebar with filtering options
st.sidebar.header("Filter Options")
selected_category = st.sidebar.multiselect(
    "Filter by Category",
    options=categories,
    default=[]
)

# Create the main input area
user_query = st.text_area(
    "Describe the UI template you're looking for",
    height=100,
    placeholder="Example: A modern dark theme dashboard for a finance app with analytics features"
)

num_results = st.slider(
    "Number of recommendations",
    min_value=2,
    max_value=9,
    value=6,
    step=1
)

cols_per_row = st.select_slider(
    "Templates per row",
    options=[2, 3, 4],
    value=3
)

# Add a search button
search_button = st.button("🔍 Search Templates")

@st.cache_resource
def load_recommender():
    return SmartUIRecommender.load_model()

# Initialize the recommender
recommender = load_recommender()

if search_button and user_query:
    with st.spinner("Searching for UI templates..."):
        # Get recommendations
        recommendations = recommender.get_recommendations(user_query, n_recommendations=num_results)
        
        # Filter by selected categories if any
        if selected_category:
            recommendations = [
                rec for rec in recommendations 
                if any(cat.lower() in rec['category'].lower() for cat in selected_category)
            ]
        
        if not recommendations:
            st.warning("No matching templates found. Try adjusting your search criteria.")
        else:
            # Display results in a grid
            st.subheader("Recommended UI Templates")
            
            # Create rows of columns
            for i in range(0, len(recommendations), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(recommendations):
                        rec = recommendations[i + j]
                        with col:
                            try:
                                image = Image.open(rec['path'])
                                st.image(image, caption=f"Category: {rec['category']}\nConfidence: {rec['similarity_score']:.2f}")
                                st.markdown(f"**Template**: {rec['template_name']}")
                            except Exception as e:
                                st.error(f"Error loading image: {str(e)}")

# Add footer
st.markdown("---")
st.markdown("Made with ❤️ by Your Name")
