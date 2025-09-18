import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score,f1_score,ConfusionMatrixDisplay
import preprocessing
import pickle

data = pd.read_csv('covtype.csv')

X_train,X_test,y_train,y_test,scaler = preprocessing.preprocessing(data)


rf = RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)
y_test_pred = rf.predict(X_test)
print("Accuracy :", round(accuracy_score(y_test, y_test_pred), 4))
print("Macro F1 Score :", round(f1_score(y_test, y_test_pred, average='macro'), 4))
print("Weighted F1 Score :", round(f1_score(y_test, y_test_pred, average='weighted'), 4))
print("Accuracy:", accuracy_score(y_test, y_test_pred))

with open("scaler.pkl","wb") as f:
    pickle.dump(scaler,f)
with open("rf_model","wb") as f:
    pickle.dump(rf,f)

