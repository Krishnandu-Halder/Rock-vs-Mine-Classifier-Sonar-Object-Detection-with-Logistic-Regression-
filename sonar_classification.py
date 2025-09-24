# Rock vs Mine Prediction using Logistic Regression
# Author: Krishnendu Halder

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
sonar_data = pd.read_csv('sonar.csv', header=None)

# Features (X) and Labels (Y)
X = sonar_data.drop(columns=60, axis=1)
Y = sonar_data[60]

# Split the data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=1
)

print("Dataset shape:", X.shape)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Initialize and train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Evaluate training accuracy
X_train_prediction = model.predict(X_train)
training_accuracy = accuracy_score(Y_train, X_train_prediction)
print("Accuracy on training data:", training_accuracy)

# Evaluate testing accuracy
X_test_prediction = model.predict(X_test)
test_accuracy = accuracy_score(Y_test, X_test_prediction)
print("Accuracy on testing data:", test_accuracy)

# Prediction on a single input data
input_data = (
    0.0856, 0.0454, 0.0382, 0.0203, 0.0385, 0.0534, 0.2140, 0.3110, 0.2837,
    0.2751, 0.2707, 0.0946, 0.1020, 0.4519, 0.6737, 0.6699, 0.7066, 0.5632,
    0.3785, 0.2721, 0.5297, 0.7697, 0.8643, 0.9304, 0.9372, 0.6247, 0.6024,
    0.6810, 0.5047, 0.5775, 0.4754, 0.2400, 0.2779, 0.1997, 0.5305, 0.7409,
    0.7775, 0.4424, 0.1416, 0.3508, 0.4482, 0.4208, 0.3054, 0.2235, 0.2611,
    0.2798, 0.2392, 0.2021, 0.1326, 0.0358, 0.0128, 0.0172, 0.0138, 0.0079,
    0.0037, 0.0051, 0.0258, 0.0102, 0.0037, 0.0037
)

# Convert input data to numpy array and reshape
input_data_as_numpy_array = np.asarray(input_data).reshape(1, -1)

# Prediction
prediction = model.predict(input_data_as_numpy_array)

print("Prediction:", prediction[0])
if prediction[0] == 'R':
    print("The object is a Rock 🪨")
else:
    print("The object is a Mine 💣")
