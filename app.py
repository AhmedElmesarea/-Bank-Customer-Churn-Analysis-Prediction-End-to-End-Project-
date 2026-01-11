import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load models & preprocessors
le_Gender = joblib.load('le_Gender.pkl')
le_Geography = joblib.load('le_Geography.pkl')
scaler = joblib.load('mms_scaler.pkl')
model = joblib.load('XGBClassifier_model.pkl')


@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    p_class = None

    if request.method == 'POST':
        try:
            CreditScore = int(request.form['CreditScore'])
            Geography = request.form['Geography']
            Gender = request.form['Gender']
            Age = int(request.form['Age'])
            Tenure = int(request.form['Tenure'])
            Balance = float(request.form['Balance'])
            NumOfProducts = int(request.form['NumOfProducts'])
            HasCrCard = int(request.form['HasCrCard'])
            IsActiveMember = int(request.form['IsActiveMember'])
            EstimatedSalary = float(request.form['EstimatedSalary'])

            Geography_t = le_Geography.transform([Geography])[0]
            Gender_t = le_Gender.transform([Gender])[0]

            X = np.array([
                CreditScore,
                Geography_t,
                Gender_t,
                Age,
                Tenure,
                Balance,
                NumOfProducts,
                HasCrCard,
                IsActiveMember,
                EstimatedSalary
            ]).reshape(1, -1)

            X_scaled = scaler.transform(X)
            result = model.predict(X_scaled)[0]

            if result == 1:
                prediction = "⚠️ Customer is likely to leave the bank"
                p_class = "danger"
            else:
                prediction = "✅ Customer is likely to stay with the bank"
                p_class = "success"

        except Exception as e:
            prediction = f"Error: {e}"
            p_class = "danger"

        return render_template(
            'index.html',
            prediction=prediction,
            p_class=p_class
        )
    else:
        return render_template('index.html',prediction=None)

if __name__ == '__main__':
    app.run(debug=True)
