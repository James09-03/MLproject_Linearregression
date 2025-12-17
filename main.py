# y=mx+c
# m,c are constants
# y is output,x is input

#step1 : Imports
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

#step2 : Load data
df = pd.read_csv('dataset.csv')

#step3 : Defining Input and Output
x = df[["experience"]]
y = df[["salary"]]

#step4 : Split data for training and testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

#step5 : Train the Model
mdl = LinearRegression()
mdl.fit(x_train, y_train)

#step6 : Prediction
y_pred = mdl.predict(x_test)

print(y_pred)