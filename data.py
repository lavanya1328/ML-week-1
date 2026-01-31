import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv("diabetes.csv")   

distance = df[['BMI']]             
fuel = df['Diabetes_binary']     

distance_train, distance_test, fuel_train, fuel_test = train_test_split(
    distance, fuel, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(distance_train, fuel_train)

m = model.coef_[0]
c = model.intercept_

print(f"Linear Regression Equation: Diabetes = {m:.2f} × BMI + {c:.2f}")

user_distance = float(input("Enter BMI value: "))

user_distance_df = pd.DataFrame({'BMI': [user_distance]})

predicted_fuel = model.predict(user_distance_df)

print(f"Predicted diabetes value for BMI {user_distance} is {predicted_fuel[0]:.2f}")
