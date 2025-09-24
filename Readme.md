# Rock vs Mine Classification using Logistic Regression

This project is a **Machine Learning classification model** that predicts whether an object detected by sonar is a **Rock** or a **Mine**.  
It uses the [Sonar Dataset](https://archive.ics.uci.edu/ml/datasets/connectionist+bench/sonar) from the UCI Machine Learning Repository.

---

## 🚀 Features
- Data preprocessing using **Pandas** and **NumPy**
- Train-test split with **Scikit-learn**
- Logistic Regression model for classification
- Evaluation of model accuracy on training and testing data
- Single input prediction to classify Rock 🪨 or Mine 💣

---

## 📂 Dataset
The dataset used is **sonar.csv**, containing 208 samples with 60 numerical features and one label column:
- **R** → Rock  
- **M** → Mine  

---

## ⚙️ Installation & Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/rock-vs-mine.git
   cd rock-vs-mine
   
   ```


2. Install dependencies:
   ```bash
    pip install -r requirements.txt 
    
    or 

    pip install numpy pandas scikit-learn
```
3. Run the script:
   ```bash
    python sonar_classification.py
    ```
