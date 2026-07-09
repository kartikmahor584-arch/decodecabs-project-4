

"""
StyleMatch - AI Recommendation Logic (Console / pandas version)
Project 3: A simple content-based recommendation system.
 
Goal
----
Take user preferences (style, color, occasion, budget), compare them against
a catalog of items using similarity logic, and display the best matches.
 
This version shows two ways to compute "similarity", so you can see the
logic explicitly instead of it being hidden in a library call:
 
  1. Weighted attribute overlap   (simple, explainable, no dependencies)
  2. Cosine similarity on one-hot vectors  (the classic ML approach, via
     pandas + numpy)
 
Run it:  python style_match.py
"""
 
import pandas as pd
import numpy as np
 
 
# ---------------------------------------------------------------------------
# 1. Catalog - the "items" our system can recommend
# ---------------------------------------------------------------------------
CATALOG = [
    {"name": "Weekend Denim Jacket",      "desc": "Relaxed indigo denim, cotton lining.",       "style": "Casual",    "color": "Neutral", "occasion": "Everyday", "budget": "Budget"},
    {"name": "Tailored Charcoal Blazer",  "desc": "Structured wool-blend blazer for the office.","style": "Formal",    "color": "Dark",    "occasion": "Work",     "budget": "Premium"},
    {"name": "Trail Running Jacket",      "desc": "Windproof shell built for movement.",         "style": "Sporty",    "color": "Bold",    "occasion": "Outdoor",  "budget": "Mid-range"},
    {"name": "Flowy Boho Maxi Dress",     "desc": "Printed rayon dress with tassel trim.",       "style": "Bohemian",  "color": "Pastel",  "occasion": "Everyday", "budget": "Mid-range"},
    {"name": "Sequin Party Top",          "desc": "Statement sequins for a night out.",          "style": "Formal",    "color": "Bold",    "occasion": "Party",    "budget": "Mid-range"},
    {"name": "Classic White Sneaker Set", "desc": "Minimal sneaker + tee combo.",                "style": "Casual",    "color": "Neutral", "occasion": "Everyday", "budget": "Budget"},
    {"name": "Performance Track Suit",    "desc": "Moisture-wicking two-piece set.",             "style": "Sporty",    "color": "Dark",    "occasion": "Outdoor",  "budget": "Budget"},
    {"name": "Silk Wrap Blouse",          "desc": "Soft draped silk for the workday.",           "style": "Formal",    "color": "Pastel",  "occasion": "Work",     "budget": "Premium"},
    {"name": "Embroidered Kimono",        "desc": "Lightweight layering piece with detail.",     "style": "Bohemian",  "color": "Bold",    "occasion": "Party",    "budget": "Mid-range"},
    {"name": "Everyday Linen Set",        "desc": "Breathable neutral linen shirt & shorts.",    "style": "Casual",    "color": "Neutral", "occasion": "Outdoor",  "budget": "Mid-range"},
    {"name": "Velvet Evening Gown",       "desc": "Deep-toned gown for formal events.",          "style": "Formal",    "color": "Dark",    "occasion": "Party",    "budget": "Premium"},
    {"name": "Pastel Yoga Set",           "desc": "Soft-tone stretch fabric for studio or street.","style": "Sporty",   "color": "Pastel",  "occasion": "Everyday", "budget": "Budget"},
]
 
ATTRIBUTES = ["style", "color", "occasion", "budget"]
 
# Attribute weights - how much each preference should count toward the match.
# This is the "logic" behind the recommendation: not every preference matters
# equally, so style and occasion count more than color and budget.
WEIGHTS = {"style": 3, "occasion": 2, "color": 1, "budget": 1}
 
OPTIONS = {
    "style":    ["Casual", "Formal", "Sporty", "Bohemian"],
    "color":    ["Neutral", "Bold", "Pastel", "Dark"],
    "occasion": ["Everyday", "Work", "Party", "Outdoor"],
    "budget":   ["Budget", "Mid-range", "Premium"],
}
 
 
# ---------------------------------------------------------------------------
# 2. Collect user preferences
# ---------------------------------------------------------------------------
def ask_preferences() -> dict:
    print("=" * 56)
    print("  STYLEMATCH - tell us what you like")
    print("=" * 56)
    answers = {}
    for attr in ATTRIBUTES:
        choices = OPTIONS[attr]
        print(f"\n{attr.capitalize()}:")
        for i, choice in enumerate(choices, start=1):
            print(f"  {i}. {choice}")
        while True:
            raw = input(f"Pick 1-{len(choices)}: ").strip()
            if raw.isdigit() and 1 <= int(raw) <= len(choices):
                answers[attr] = choices[int(raw) - 1]
                break
            print("  Please enter a valid number.")
    return answers
 
 
# ---------------------------------------------------------------------------
# 3a. Approach 1 - weighted attribute overlap (explainable, no ML library)
# ---------------------------------------------------------------------------
def weighted_overlap_scores(df: pd.DataFrame, prefs: dict) -> pd.DataFrame:
    max_score = sum(WEIGHTS.values())
 
    def score_row(row):
        earned = sum(WEIGHTS[a] for a in ATTRIBUTES if row[a] == prefs[a])
        return earned
 
    df = df.copy()
    df["score"] = df.apply(score_row, axis=1)
    df["match_pct"] = (df["score"] / max_score * 100).round().astype(int)
    return df.sort_values("score", ascending=False)
 
 
# ---------------------------------------------------------------------------
# 3b. Approach 2 - cosine similarity on one-hot encoded vectors
# ---------------------------------------------------------------------------
def cosine_similarity_scores(df: pd.DataFrame, prefs: dict) -> pd.DataFrame:
    # One-hot encode catalog attributes, weighting each column by importance
    encoded = pd.get_dummies(df[ATTRIBUTES])
    weight_vector = pd.Series(1.0, index=encoded.columns)
    for attr in ATTRIBUTES:
        for col in encoded.columns:
            if col.startswith(attr + "_"):
                weight_vector[col] = WEIGHTS[attr]
 
    weighted_matrix = encoded.values * weight_vector.values
 
    # Encode the user's answers the same way, as a single "query vector"
    user_row = pd.DataFrame([prefs])
    user_encoded = pd.get_dummies(user_row[ATTRIBUTES])
    # Align columns with the catalog's encoding (fill any missing with 0)
    user_encoded = user_encoded.reindex(columns=encoded.columns, fill_value=0)
    user_vector = (user_encoded.values * weight_vector.values)[0]
 
    # Cosine similarity = dot product / (norm_a * norm_b)
    norms = np.linalg.norm(weighted_matrix, axis=1) * np.linalg.norm(user_vector)
    norms[norms == 0] = 1e-9  # avoid divide-by-zero
    similarities = weighted_matrix @ user_vector / norms
 
    df = df.copy()
    df["cosine_sim"] = similarities
    df["cosine_pct"] = (df["cosine_sim"] * 100).round().astype(int)
    return df.sort_values("cosine_sim", ascending=False)
 
 
# ---------------------------------------------------------------------------
# 4. Display results
# ---------------------------------------------------------------------------
def show_results(ranked: pd.DataFrame, prefs: dict, score_col: str, pct_col: str, top_n=3):
    print("\n" + "-" * 56)
    print("  TOP MATCHES")
    print("-" * 56)
    for rank, (_, row) in enumerate(ranked.head(top_n).iterrows(), start=1):
        print(f"\n#{rank}  {row['name']}  -  {row[pct_col]}% match")
        print(f"     {row['desc']}")
        tags = []
        for attr in ATTRIBUTES:
            hit = row[attr] == prefs[attr]
            mark = "[x]" if hit else "[ ]"
            tags.append(f"{attr}={row[attr]} {mark}")
        print("     " + " | ".join(tags))
 
 
# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    df = pd.DataFrame(CATALOG)
    prefs = ask_preferences()
 
    print("\nYour preferences:", prefs)
 
    # Method 1: simple weighted overlap
    overlap_ranked = weighted_overlap_scores(df, prefs)
    show_results(overlap_ranked, prefs, "score", "match_pct")
 
    # Method 2: cosine similarity (should agree closely with method 1 here,
    # since both use the same weighting - this demonstrates that a formal
    # similarity metric and a hand-rolled scoring rule can express the same
    # underlying logic)
    print("\n" + "=" * 56)
    print("  Cross-check with cosine similarity (pandas + numpy)")
    print("=" * 56)
    cosine_ranked = cosine_similarity_scores(df, prefs)
    show_results(cosine_ranked, prefs, "cosine_sim", "cosine_pct")
 
 
if __name__ == "__main__":
    main()
 
