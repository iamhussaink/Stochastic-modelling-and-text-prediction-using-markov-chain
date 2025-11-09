import streamlit as st
import pickle
import random
import re
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Set
import os
import math # Added math import

# ----------------------------------------------------------------------
# Markov Model Class Definition (MUST be the FINAL, IMPROVED VERSION)
# ----------------------------------------------------------------------

# NOTE: The helper functions are kept as they are used by complete_sentence
def clean_and_normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    allowed_chars = r"[^a-z0-9.,!?;:()\"' -]"
    cleaned_text = re.sub(allowed_chars, ' ', text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    return cleaned_text

def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[\w']+|[.,!?;:()\"-]", text)
    tokens = [t for t in tokens if t]
    return tokens

def filter_single_characters(tokens: List[str]) -> List[str]:
    allowed_single_chars = {'a', 'i', 'o'} 
    filtered_tokens = []
    for t in tokens:
        if len(t) == 1 and t not in allowed_single_chars and t.isalpha():
            pass
        else:
            filtered_tokens.append(t)
    return filtered_tokens

# --- NEW Markov Model Class (Includes Backoff Structure) ---
class MarkovModel:
    """k-order Markov (n-gram) model for next word prediction with simple Backoff."""
    def __init__(self, order: int = 2):
        self.order = order
        # Store context counts for all orders up to self.order
        self.ngram_models: Dict[int, Tuple[Dict, Counter]] = {}
        self.vocab: Set[str] = set() # Now a Set
        self.sentence_enders = {'.', '!', '?'}
        self.total_tokens = 0
        self.unigram_counts = Counter() # For safe access if needed

    # The fit, sequence_log_prob, and perplexity methods are omitted as they are not
    # needed for generation in the Streamlit app, but their attributes (like ngram_models)
    # MUST be defined for successful unpickling of the trained object.

    def get_raw_probs(self, history: Tuple[str, ...], order: int, laplace: float = 1.0) -> Dict[str, float]:
        """Calculates probabilities for a specific order and history using Laplace smoothing."""
        if order not in self.ngram_models:
            return {} 
        
        context_counts, history_counts = self.ngram_models[order]
        
        # Pad history if necessary
        if len(history) < order:
            history = tuple(['<s>'] * (order - len(history)) + list(history))
        
        hist = history[-order:]
        counts = context_counts.get(hist, Counter())
        V = len(self.vocab)
        
        # Denominator with Laplace smoothing
        denom = history_counts.get(hist, 0) + laplace * V
        
        if denom == 0:
            return {} 
        
        probs: Dict[str, float] = {}
        for w in self.vocab:
            num = counts.get(w, 0) + laplace
            probs[w] = num / denom
            
        return probs

    def predict_next(self, history: List[str], top_k: int = 5, laplace: float = 1.0) -> List[Tuple[str, float]]:
        """Predicts the next word using Simple Backoff."""
        
        current_history = tuple(history)
        probs_dict = {}

        for n in range(self.order, 0, -1):
            
            # Ensure history is the correct length for order n
            hist = current_history[-n:]
            if len(hist) < n:
                hist = tuple(['<s>'] * (n - len(hist)) + list(hist))
            
            probs_dict = self.get_raw_probs(hist, n, laplace)
            
            if n > 1:
                # Check for history count (for backoff decision)
                _, history_counts = self.ngram_models[n]
                if history_counts.get(hist, 0) > 0:
                    break 
            else:
                # Always use the unigram model if n=1
                break
        
        if not probs_dict:
            # Should be caught by n=1 check, but as a safeguard, fall back to unigram
            probs_dict = self.get_raw_probs(('',), 1, laplace)
        
        probs = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
        return probs[:top_k]

    def choose_next_word(self, history: List[str], laplace: float = 1.0) -> str:
        """Selects the next word based on predicted probabilities."""
        preds = self.predict_next(history, top_k=len(self.vocab), laplace=laplace)
        if not preds:
            return random.choice(list(self.vocab))
        
        words, probabilities = zip(*preds)
        total_prob = sum(probabilities)
        if total_prob == 0:
            return random.choice(list(words))
            
        normalized_probabilities = [p / total_prob for p in probabilities]
        return random.choices(words, weights=normalized_probabilities, k=1)[0]
        
    def complete_sentence(self, start_text: str, max_length: int = 20) -> str:
        """Generates a completion for an incomplete sentence."""
        cleaned_start = clean_and_normalize_text(start_text)
        tokenized_start = tokenize(cleaned_start)
        
        # Replace OOV words in input with <UNK>
        current_tokens = [t if t in self.vocab or not t.isalpha() else '<UNK>' for t in filter_single_characters(tokenized_start)]

        if not current_tokens:
            current_tokens = ['the']
        
        generated_tokens = list(current_tokens)
        
        for _ in range(max_length):
            history = generated_tokens[-self.order:] 
            next_word = self.choose_next_word(history)
            
            if next_word in self.sentence_enders:
                generated_tokens.append(next_word)
                break

            generated_tokens.append(next_word)
            
        # Reconstruct the sentence with proper spacing for punctuation
        completion_text = generated_tokens[0]
        for token in generated_tokens[1:]:
            if token in self.sentence_enders or token in [',', ':', ';', ')', ']', '"']:
                completion_text += token
            elif completion_text.endswith('(') or completion_text.endswith('['):
                completion_text += token
            else:
                completion_text += ' ' + token
                
        if completion_text:
            completion_text = completion_text[:1].upper() + completion_text[1:]

        return completion_text
        
# ----------------------------------------------------------------------
# Streamlit App Logic (No changes to this section needed)
# ----------------------------------------------------------------------

MODEL_FILE = 'markov_model.pkl'

@st.cache_resource
def load_markov_model():
    """Load the trained Markov model from a pickle file."""
    if not os.path.exists(MODEL_FILE):
        st.error(f"Error: Model file '{MODEL_FILE}' not found. Please ensure it is in the same directory as app.py.")
        return None
    try:
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# --- Main Streamlit App ---

st.set_page_config(
    page_title="Harry Potter Text Generator",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("🧙 Harry Potter Markov Chain Generator")
st.markdown("Enter a starting phrase, and the Markov Model (N-gram) trained on the entire book series will complete it.")

# 1. Load Model
model = load_markov_model()

if model:
    st.sidebar.header("Model Details")
    st.sidebar.markdown(f"**Order (N):** {model.order}-gram")
    
    # 💥 CRITICAL FIX: Accessing the vocabulary size correctly
    st.sidebar.markdown(f"**Vocabulary Size:** {len(model.vocab):,}") 
    
    st.info("Try starting phrases like: 'Harry saw the', 'Dumbledore smiled and', or 'Snape looked at'")
    
    # 2. User Input
    start_phrase = st.text_input(
        "Enter your starting phrase:",
        value="Hermione closed the book"
    )
    
    max_len = st.slider("Max Completion Length (Words)", min_value=5, max_value=40, value=15)
    
    # 3. Generation Button
    if st.button("Generate Sentence", type="primary"):
        if start_phrase:
            with st.spinner("Casting the spell..."):
                # Clean input and generate completion
                completion = model.complete_sentence(start_phrase, max_length=max_len)
            
            st.subheader("🔮 Generated Completion")
            st.markdown(f"**{completion}**")
            
            # Show history for context
            history = completion.lower().split()[-model.order:]
            st.caption(f"Model used a {model.order}-word history: `{history}` for prediction.")
        else:
            st.warning("Please enter a starting phrase.")

else:
    st.error("The Markov Model could not be loaded. Please check the console for details and ensure 'markov_model.pkl' is present.")