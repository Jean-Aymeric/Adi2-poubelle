import pandas
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

enquete = pandas.read_excel("enquete.xlsx")
prevision = pandas.read_excel("prevision.xlsx")

columnNamesX =["anneeArrivee",
              "nbPersonnes",
              "categorie",
              "typeLogement",
              "commune"]
columnNamey = "choixPoubelle"

labelEncoders = {}
for column in columnNamesX:
    labelEncoders[column] = LabelEncoder()
    enquete[column] = labelEncoders[column].fit_transform(enquete[column])
    prevision[column] = enquete[column]

X = enquete.drop(columns=columnNamey).drop(columns="foyer")
y = enquete[columnNamey]

# model = LogisticRegression(C=1e6, max_iter=1000, tol=1e-6, solver="liblinear", random_state=0)
model = RandomForestClassifier(n_estimators=100, random_state=0)
model.fit(X, y)

print("Score : ", model.score(X, y))
predictions = model.predict(prevision)
print(predictions[0])