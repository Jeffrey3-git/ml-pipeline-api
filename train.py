import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def run_ml_pipeline():
    print("Step 1: Loading dataset...")
    # Load a standard dataset (Iris classification: predicting flower species)
    iris = load_iris()
    X, y = iris.data, iris.target

    print("Step 2: Preprocessing and splitting data...")
    # Split data: 80% for training, 20% for testing the model's accuracy
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale the features so all input numbers have a similar statistical range
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Step 3: Training the Random Forest model...")
    # Initialize and train a highly stable classification model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    print("Step 4: Evaluating model performance...")
    # Test the model on the 20% unseen data
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")
    print("Detailed Classification Report:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))

    print("Step 5: Exporting artifacts for production deployment...")
    joblib.dump(model, "saved_model.pkl")
    joblib.dump(scaler, "saved_scaler.pkl")
    print("Artifacts saved successfully as 'saved_model.pkl' and 'saved_scaler.pkl'!")

if __name__ == "__main__":
    run_ml_pipeline()
