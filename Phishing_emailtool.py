# Importing necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox

# Function to load and clean the dataset
def load_and_clean_data(file_path):
    data = pd.read_csv(file_path)
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=["Unnamed: 0"])
    data = data.dropna(subset=['Email Text'])
    return data

# Function to train the model
def train_model(data):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X = vectorizer.fit_transform(data['Email Text'])
    y = data['Email Type'].apply(lambda x: 1 if x == "Phishing Email" else 0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["Safe Email", "Phishing Email"]))
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["Safe Email", "Phishing Email"], 
                yticklabels=["Safe Email", "Phishing Email"])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()
    return model, vectorizer

# Function to predict if the text is phishing or not
def predict_text(model, vectorizer, input_text):
    transformed_text = vectorizer.transform([input_text])
    prediction = model.predict(transformed_text)
    return "Phishing Email" if prediction[0] == 1 else "Safe Email"

# Function to create GUI
def create_gui(model, vectorizer):
    root = tk.Tk()
    root.title("Phishing Email Detector")
    root.geometry("500x400")

    tk.Label(root, text="Enter Text to Analyze:", font=("Helvetica", 14)).pack(pady=10)
    text_entry = tk.Text(root, height=10, width=50, font=("Helvetica", 12))
    text_entry.pack(pady=10)

    def on_check():
        input_text = text_entry.get("1.0", tk.END).strip()
        if input_text:
            result = predict_text(model, vectorizer, input_text)
            messagebox.showinfo("Prediction Result", f"The text is classified as: {result}")
        else:
            messagebox.showwarning("Input Needed", "Please enter text to analyze.")

    tk.Button(root, text="Check Text", command=on_check, font=("Helvetica", 12), bg="blue", fg="white").pack(pady=20)
    root.mainloop()

# Main script
if __name__ == "__main__":
    file_path = 'C:/Users/Siddhant/Downloads/Phishing_Email.csv'
    data = load_and_clean_data(file_path)
    model, vectorizer = train_model(data)
    create_gui(model, vectorizer)
