import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = pd.DataFrame({
    "Name": ["abc", "pqr", "def", "ghi", "jkl"],
    "roll_no": ["01", "02", "03", "04", "05"],
    "marks": [86, 89, 98, 45, 56],
    "study_hour": [2, 3, 6, 1, 2]
})


X = data[["study_hour"]]   
y = data["marks"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)
