import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def load_toxicity_data(sample_size: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Load the Jigsaw toxicity comments dataset from zip file, or fall back to synthetic data if not found."""
    zip_path = RAW_DIR / "jigsaw-toxic-comment-classification-challenge.zip"
    
    if zip_path.exists():
        print(f"Jigsaw Toxicity zip found: {zip_path}")
        try:
            with zipfile.ZipFile(zip_path) as z_outer:
                # Read nested train.csv.zip
                train_zip_data = z_outer.read("train.csv.zip")
                with zipfile.ZipFile(io.BytesIO(train_zip_data)) as z_inner:
                    train_csv_data = z_inner.read("train.csv")
                    df = pd.read_csv(io.BytesIO(train_csv_data))
            
            print(f"Dataset loaded successfully with {len(df)} rows.")
            # Basic validation
            required_cols = ["comment_text", "toxic"]
            for col in required_cols:
                if col not in df.columns:
                    raise KeyError(f"Missing required column: {col}")
            
            # Fill missing text
            df["comment_text"] = df["comment_text"].fillna("")
            
            # Sample for speed if needed
            if len(df) > sample_size:
                print(f"Sampling {sample_size} rows for speed...")
                df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
            return df
            
        except Exception as e:
            print(f"Error loading zip file: {e}. Falling back to synthetic reviews.")
    else:
        print("Jigsaw Toxicity zip not found in data/raw. Generating synthetic review dataset...")
        
    # Fallback to generating high-quality synthetic review dataset
    np.random.seed(seed)
    
    clean_comments = [
        "Love this product! Super fast shipping and quality is amazing.",
        "Nice design and fits perfectly. Will definitely buy again.",
        "The item is okay, not the best but works fine for the price.",
        "Shipping took a bit long, but customer support was very helpful.",
        "Highly recommended! Five stars for the seller.",
        "Item as described. Thank you!",
        "Excellent quality, fits perfectly, fast shipping.",
        "Very happy with this purchase. Highly recommend to everyone."
    ]
    
    toxic_comments = [
        "This seller is a fucking scammer! Do not buy from this piece of shit!",
        "Ugly trash product. Go to hell you useless scammers!",
        "Stupid seller, go kill yourself. Fucking hate this shop.",
        "I will find your warehouse and burn it to the ground! Die you bastards!",
        "Total garbage, seller is a dumb idiot. Absolute garbage customer service.",
        "Fuck this shop, piece of junk. Worst experience ever.",
        "Shut up and refund my money you cheap thieves. Scam company!",
        "You people are disgusting scammers. Hope you get cancer."
    ]
    
    # Generate mock reviews
    records = []
    for i in range(sample_size):
        is_toxic = np.random.choice([0, 1], p=[0.85, 0.15])
        if is_toxic == 1:
            comment = np.random.choice(toxic_comments)
            records.append({
                "comment_text": comment,
                "toxic": 1,
                "severe_toxic": np.random.choice([0, 1], p=[0.7, 0.3]),
                "obscene": np.random.choice([0, 1], p=[0.2, 0.8]),
                "threat": np.random.choice([0, 1], p=[0.8, 0.2]),
                "insult": np.random.choice([0, 1], p=[0.2, 0.8]),
                "identity_hate": np.random.choice([0, 1], p=[0.9, 0.1])
            })
        else:
            comment = np.random.choice(clean_comments)
            records.append({
                "comment_text": comment,
                "toxic": 0,
                "severe_toxic": 0,
                "obscene": 0,
                "threat": 0,
                "insult": 0,
                "identity_hate": 0
            })
            
    return pd.DataFrame(records)

def train_toxicity_model(df: pd.DataFrame, max_features: int = 2000) -> tuple:
    """Train a simple TF-IDF + Logistic Regression binary classifier to predict toxicity score."""
    # Define overall is_toxic flag (any category being 1)
    label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    # Ensure all labels exist in dataframe (fill if missing)
    for col in label_cols:
        if col not in df.columns:
            df[col] = 0
            
    df["is_toxic"] = df[label_cols].max(axis=1)
    
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    X = vectorizer.fit_transform(df["comment_text"])
    y = df["is_toxic"]
    
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(X, y)
    
    return vectorizer, model

def predict_toxicity(texts: list, vectorizer: TfidfVectorizer, model: LogisticRegression) -> np.ndarray:
    """Predict toxicity probabilities (risk score 0-1) for list of comments."""
    X = vectorizer.transform(texts)
    return model.predict_proba(X)[:, 1]

def calculate_risk_scores(df_comments: pd.DataFrame, toxicity_probs: np.ndarray, item_ids: list = None) -> pd.DataFrame:
    """Map comments to item IDs and compute product-level risk aggregates."""
    df = df_comments.copy()
    df["toxicity_score"] = toxicity_probs
    df["is_flagged"] = (df["toxicity_score"] >= 0.5).astype(int)
    
    # Map to itemids
    np.random.seed(42)
    if item_ids is None or len(item_ids) == 0:
        # Dummy item ids if not provided
        item_ids = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]
        
    # Inject itemid. To simulate a "review attack" or a problematic seller, 
    # we will assign toxic reviews heavily to a few specific items.
    toxic_hotspots = item_ids[:3]  # The first 3 items are hotspots
    normal_items = item_ids[3:]
    
    assigned_items = []
    for idx, row in df.iterrows():
        if row["is_flagged"] == 1:
            # 70% chance to go to a hotspot item, 30% chance to go to normal
            if np.random.rand() < 0.7:
                item = np.random.choice(toxic_hotspots)
            else:
                item = np.random.choice(normal_items)
        else:
            # Normal distribution for clean comments
            item = np.random.choice(item_ids)
        assigned_items.append(item)
        
    df["itemid"] = assigned_items
    # Assign simulated sellerid based on itemid (first two digits)
    df["sellerid"] = (df["itemid"] // 10).astype(int)
    
    # Aggregate by itemid
    risk_summary = df.groupby(["itemid", "sellerid"]).agg(
        total_reviews=("comment_text", "count"),
        flagged_reviews=("is_flagged", "sum"),
        avg_toxicity_score=("toxicity_score", "mean")
    ).reset_index()
    
    risk_summary["violation_rate"] = (risk_summary["flagged_reviews"] / risk_summary["total_reviews"]).round(4)
    
    # Assign Risk Category
    # High: >20% violation rate AND at least 2 flagged reviews
    # Medium: >5% violation rate
    # Low: otherwise
    conditions = [
        (risk_summary["violation_rate"] >= 0.20) & (risk_summary["flagged_reviews"] >= 2),
        (risk_summary["violation_rate"] >= 0.05)
    ]
    choices = ["High Risk", "Medium Risk"]
    risk_summary["risk_category"] = np.select(conditions, choices, default="Low Risk")
    
    return risk_summary
