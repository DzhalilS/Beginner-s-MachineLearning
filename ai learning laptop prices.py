import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.metrics import r2_score

laptop_data=pd.read_csv(r"C:\Users\DzhalilS\PycharmProjects\pythonProject1\.venv\laptop_prices.csv")
X=laptop_data.drop(columns=['Weight','CPU_company','CPU_freq',
              'SecondaryStorage', 'PrimaryStorageType', 'SecondaryStorageType', 'Price_euros',
              'GPU_company','ScreenW', 'ScreenH', 'Touchscreen', 'IPSpanel', 'RetinaDisplay', 'Screen','OS'])
y=laptop_data['Price_euros']
label_encoder = LabelEncoder()
X['Company'] = label_encoder.fit_transform(X['Company'])#Encode target labels with value between 0 and n_classes-1
X['Product']=label_encoder.fit_transform(X['Product'])
X['TypeName']=label_encoder.fit_transform(X['TypeName'])
X['CPU_model']=label_encoder.fit_transform(X['CPU_model'])
X['GPU_model']=label_encoder.fit_transform(X['GPU_model'])



for i in range(10):
       X_train,X_test,y_train,y_test=train_test_split(X,y, test_size=0.2)
       model =  LinearRegression().fit(X_train,y_train)
       joblib.dump (model,'price_recommender.joblib')



       #model=joblib.load('price_recommender.joblib')
       #company = 'Apple'
       #company_encoded = label_encoder.transform([company])[0]
       #predictions=model.predict([[company_encoded,13.3,8]])
       #print (predictions)
       predictions=model.predict(X_test)
       score=r2_score(y_test,predictions) #first we put the real data and after the predictions of our model
       score_round=round(score,4)
       print (f'Total accuracy of model is: {score_round}')