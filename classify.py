import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    # Load dataset
    df = pd.read_csv('/home/emir/Desktop/BreastCancerClassification/data - data.csv')

    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(random_state=42, n_estimators=100)
    
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=== Model Evaluation Metrics ===")
    print(f"Accuracy  : {accuracy:.4f} (Doğruluk)")
    print(f"Precision : {precision:.4f} (Kesinlik)")
    print(f"Recall    : {recall:.4f} (Duyarlılık / Sensitivity)")
    print(f"F1-Score  : {f1:.4f} (F1-Skoru)")

if __name__ == '__main__':
    main()
