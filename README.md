# decodecabs-project-4
# 👕 StyleMatch – AI Fashion Recommendation System

StyleMatch is a content-based recommendation system built with **Python**, **Pandas**, and **NumPy**. It recommends fashion items based on a user's preferences for **style, color, occasion, and budget**.

The project demonstrates two different recommendation approaches:
- **Weighted Attribute Overlap** – A simple, explainable scoring method.
- **Cosine Similarity** – A classic machine learning similarity technique using one-hot encoding.

## 🚀 Features

- Interactive console-based interface
- Personalized fashion recommendations
- Explainable weighted scoring algorithm
- Cosine similarity implementation
- Content-based recommendation system
- Beginner-friendly and well-structured code
- Uses Pandas for data handling and NumPy for similarity calculations

## 🛠️ Technologies Used

- Python 3
- Pandas
- NumPy

## 📂 Project Structure

```
style_match.py
README.md
```

## ▶️ How to Run

1. Clone the repository

```bash
git clone https://github.com/your-username/StyleMatch.git
```

2. Navigate to the project folder

```bash
cd StyleMatch
```

3. Install dependencies

```bash
pip install pandas numpy
```

4. Run the project

```bash
python style_match.py
```

## 🧠 How It Works

The user selects:
- Style
- Color
- Occasion
- Budget

The system compares these preferences with a catalog of fashion items using:

### 1. Weighted Attribute Overlap
Each matching attribute receives a predefined weight:
- Style → 3
- Occasion → 2
- Color → 1
- Budget → 1

The total score is converted into a match percentage.

### 2. Cosine Similarity
The catalog is one-hot encoded and compared against the user's preference vector using cosine similarity, producing similarity scores between 0 and 1.

## 📌 Learning Outcomes

- Content-Based Recommendation Systems
- Feature Encoding
- Cosine Similarity
- Explainable AI Logic
- Data Processing with Pandas
- Numerical Computation with NumPy

## 📄 License

This project is intended for educational and learning purposes.
