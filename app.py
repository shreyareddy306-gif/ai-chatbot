from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
data = pd.read_csv("dataset.csv")

# Convert questions to lowercase
data["question"] = data["question"].str.lower()

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(data["question"])

@app.route("/", methods=["GET", "POST"])
def home():
    response = ""

    if request.method == "POST":
        user_input = request.form["user_input"].lower()

        user_vector = vectorizer.transform([user_input])
        similarity = cosine_similarity(user_vector, question_vectors)

        best_match = similarity.argmax()
        score = similarity[0][best_match]

        if score > 0.3:
            response = data.iloc[best_match]["answer"]
        else:
            response = "Sorry, I don't understand this question yet."

    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(host="0.0.0" , port=10000)
    
