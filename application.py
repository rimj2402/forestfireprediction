import pickle
from flask import Flask,request, jsonify,render_template
import numpy as np
import pandas as pd
import sklearn.preprocessing
sklearn.preprocessing.StandardScaler

application = Flask(__name__)
app = application

# import ridge regressor aand standard scaler
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route('/predictdata', methods=['GET','POST'])
def predict_datapoint():
    if request.method == "POST":
        Temperature = float(request.form.get("Temperature"))
        Relative_Humidity = float(request.form.get("Relative_Humidity"))
        Wind_Speed = float(request.form.get("Wind_Speed"))
        Rainfall = float(request.form.get("Rainfall"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))
        
        new_data_sacledd=scaler.transform([[Temperature, Relative_Humidity, Wind_Speed, Rainfall, FFMC, DMC, ISI, Classes, Region]])
        result=ridge_model.predict(new_data_sacledd)
        
        return render_template("home.html", result=result[0])
    else:
        return render_template("home.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)