import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.pipeline import Pipeline
import pickle
import os

# Verify dataset path
dataset_path = 'spam.csv'  # Make sure this file is present in the current directory
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset file '{dataset_path}' not found in the current directory.")

# Load dataset
data = pd.read_csv(dataset_path)

# Convert 'Category' to binary 'Spam' column (1 for spam, 0 for ham)
data['Spam'] = data['Category'].apply(lambda x: 1 if x == 'spam' else 0)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data['Message'], data['Spam'], test_size=0.25, random_state=42)

# Define a pipeline for feature extraction and model training
clf = Pipeline([
    ('vectorizer', TfidfVectorizer(ngram_range=(1, 3), stop_words='english', max_df=0.95, min_df=2)),  # Bigrams + Trigrams
    ('nb', MultinomialNB(alpha=0.1))  # Optimized alpha value
])

# Train the model
clf.fit(X_train, y_train)

# Evaluate the model on the test data
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')

# Output model evaluation
print(f"Model Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# Save the trained model
model_path = 'spam_classifier_model.pkl'
with open(model_path, 'wb') as file:
    pickle.dump(clf, file)
print(f"Model successfully saved as {model_path}")