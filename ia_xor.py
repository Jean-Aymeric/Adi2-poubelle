import pandas
from pandas.core.interchange.dataframe_protocol import DataFrame

# pip install scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

X = pandas.DataFrame({
    "operand1":[0,0,1,1],
    "operand2":[0,1,0,1]
})

y = (0,1,1,0)

model = LogisticRegression(C=1e6, max_iter=100, tol=1e-6, solver="lbfgs", random_state=0)
model.fit(X, y)

print("Score : ", model.score(X, y))

newDatas = pandas.DataFrame({
    "operand1":[-2, -1, 0],
    "operand2":[-2, 1, 35]
})
predictions = model.predict(newDatas)

for (i, newData) in newDatas.iterrows():
    print(newData["operand1"], "XOR", newData["operand2"], " = ", predictions[i])
