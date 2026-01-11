import numpy as np
from flask import Flask,render_template,jsonify,request

import joblib
app=Flask(__name__)

le_Gender=joblib.load('le_Gender.pkl')
le_Geography=joblib.load('le_Geography.pkl')
model=joblib.load('XGBClassifier_model.pkl') 
scaler=joblib.load('mms_scaler.pkl')

@app.route('/')
def turn_on():
    return 'server turn on' 



@app.route('/prediction',methods=['POST','GET'])
def home():
    try:
        data=request.get_json()
        CreditScore=int(data['CreditScore'])
        Geography=data['Geography']
        Gender=data['Gender']
        Age=float(data['Age'])
        Tenure=int(data['Tenure'])
        Balance=float(data['Balance'])
        NumOfProducts=int(data['NumOfProducts'])
        HasCrCard=int(data['HasCrCard'])
        IsActiveMember=int(data['IsActiveMember'])
        EstimatedSalary=float(data['EstimatedSalary'])

        if Gender.lower() in ['male', 'female']:
            Gender = Gender.capitalize()

        if Geography.lower() in ['france','spain','germany']:
            Geography.capitalize()


        Geography_t=le_Geography.transform([Geography])[0]
        Gender_t=le_Gender.transform([Gender])[0]


        X=np.array([CreditScore,Geography_t,Gender_t,Age,Tenure,Balance,NumOfProducts,
                    HasCrCard,IsActiveMember,EstimatedSalary]).reshape(1,-1)
        X= scaler.transform(X)
        prediction=model.predict(X)[0]
       
        return jsonify ({'prediction':'Exited' if prediction==1  else 'Not Exited'})
    
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400




if __name__=='__main__':
    app.run(debug=True)