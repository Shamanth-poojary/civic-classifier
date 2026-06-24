# CivicFlow - Civic Issue Department Predictor

Welcome! CivicFlow is a simple, beginner-friendly machine learning web application that automatically routes citizen complaints to the correct municipal department (`Roads`, `Water`, `Electricity`, `Sanitation`, `Traffic`).

This project covers the full machine learning lifecycle, from custom dataset creation and text preprocessing to vectorization, training, and building an interactive web interface.

---

## Key Use Cases

This machine learning classifier has several practical applications in civic technology and municipal administration:

*   **Automated Ticketing & Routing:** Instantly route citizen complaints submitted via web portals or mobile apps to the correct municipal department (e.g., Sanitation, Roads), eliminating manual sorting delays.
*   **Smart Call Centers:** Analyze call transcripts from citizen hotlines in real-time to auto-assign cases to the right field engineers.
*   **Ambiguity Flagging & Triage:** Leverage the model's confidence scores to identify highly ambiguous complaints (e.g., issues involving both water pipelines and road damage) and escalate them to human operators for review.
*   **Trend Analysis & Resource Allocation:** Analyze historical complaints to identify which municipal departments are facing the highest volume of issues, helping administrators allocate budgets and resources effectively.

---

## How It Works under the Hood

Machine learning models do not understand raw English text. To classify complaints, we use a simple natural language processing (NLP) pipeline.

### Step 1: Text Preprocessing (Data Cleaning)
Before feeding a complaint to the model, we clean it.
- **Lowercasing**: "Street Light is Out" is normalized to "street light is out".
- **Removing Punctuation**: Characters like `!`, `,`, and `.` are removed because they do not carry semantic category meaning.
- **Stripping Whitespace**: Extra spaces are collapsed.

### Step 2: TF-IDF Vectorization (Feature Extraction)
We convert clean words into numbers using **Term Frequency-Inverse Document Frequency (TF-IDF)**.
- **Term Frequency (TF)**: Counts how often a word appears in a single complaint. If "leakage" appears, it is highly indicative.
- **Inverse Document Frequency (IDF)**: Lowers the score of common words like "the", "and", or "is" (since they appear in almost all complaints and carry no department-specific meaning) and boosts rare, descriptive keywords like "pothole" or "voltage".
- **Outcome**: Every complaint becomes a vector of numerical values representing the relative importance of its words.

### Step 3: Logistic Regression Classifier (Model Training)
We train a **Logistic Regression** model using the vectorized text.
- **Training**: The model learns to link specific mathematical word patterns with target categories (e.g. high TF-IDF for "sparking" predicts `Electricity` with high probability).
- **Inference**: For new complaints, the model calculates the probability distribution across all 5 departments and outputs the category with the highest confidence.

---

## File Structure

```text
civic-classifier/
├── dataset/
│   └── complaints.csv     # Training dataset containing complaints and departments
├── models/
│   ├── model.pkl          # Trained Logistic Regression model binary
│   └── vectorizer.pkl     # Fitted TF-IDF Vectorizer binary
├── templates/
│   └── index.html         # Premium web dashboard frontend
├── static/
│   └── style.css          # Theme styles, glassmorphism card styling, and animations
├── train_model.py         # Script to preprocess dataset, train, and save model binaries
├── app.py                 # Flask server backend serving web pages and predictions API
└── requirements.txt       # Python package dependencies
```

---

## How to Run the Project

### 1. Install Dependencies
Open a terminal in the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Train the Logistic Regression classifier and save the model:
```bash
python train_model.py
```
This script will print out the dataset distribution, output a test set evaluation report, and save the binary files into the `models/` directory.

### 3. Start the Web Server
Launch the backend Flask server:
```bash
python app.py
```
Once the server starts, open your browser and navigate to:
[http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Interactive Features

- **Quick-Select Chips**: Click any pre-configured chip (e.g. 🛣️ Roads Issue) to instantly load a sample complaint and classify it.
- **Real-time API Predictor**: Enter custom text and view the predicted department instantly.
- **Confidence Breakdown**: Observe a progress bar visualization showing the relative probability of all five departments for the given complaint text.
