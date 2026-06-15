import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
                                                                             #aqui carrega os dados
vinho_tinto = pd.read_csv("winequality-red.csv", sep=";")
vinho_branco = pd.read_csv("winequality-white.csv", sep=";")
df = pd.concat([vinho_tinto, vinho_branco], ignore_index=True)

print("PRIMEIRAS LINHAS")
print(df.head()) 
print("\nINFORMAÇÕES")
print(df.info())
print("\nVALORES NULOS")
print(df.isnull().sum())
print("\nDIMENSÕES")
print(df.shape)
                                                           #tentar fazer isto para entender se tem desbalaneamento de classe
print("\nDISTRIBUIÇÃO DAS CLASSES")
print(df["quality"].value_counts().sort_index())
                                                             #pre pr
X = df.drop("quality", axis=1)
y = df["quality"]
print("\nDIMENSÕES X E Y")
print("X:", X.shape)
print("y:", y.shape)
                                                                   #dividir o dataset em treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nDIVISÃO DOS DADOS")
print("Treino:", X_train.shape)
print("Teste:", X_test.shape)
                                                         #a partir daqui começar os meus modelos 
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)                                             #decision tree
prev_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test, prev_dt)
                                                                          # KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
prev_knn = knn.predict(X_test)
acc_knn = accuracy_score(y_test, prev_knn)
                                                         #random forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf.fit(X_train, y_train)
prev_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, prev_rf)

print("\nRESULTADOS DOS MODELOS")

print(f"Decision Tree: {acc_dt * 100:.2f}%")
print(f"KNN: {acc_knn * 100:.2f}%")
print(f"Random Forest: {acc_rf * 100:.2f}%")

print("\nMATRIZ DE CONFUSÃO - RANDOM FOREST")
matriz = confusion_matrix(y_test, prev_rf)
print(matriz)

print("\nRELATÓRIO DE CLASSIFICAÇÃO")
print(classification_report(
    y_test,
    prev_rf,
    zero_division=0  # evita erro quando alguma classe não é prevista
))
novo_vinho = pd.DataFrame([{
"fixed acidity": 7.4,
"volatile acidity": 0.70,
"citric acid": 0.00,
 "residual sugar": 1.9,
"chlorides": 0.076,
"free sulfur dioxide": 11,
"total sulfur dioxide": 34,
"density": 0.9978,
"pH": 3.51,
"sulphates": 0.56,
"alcohol": 9.4
}])

qualidade_prevista = rf.predict(novo_vinho)

print("\nINFERÊNCIA")
print("Qualidade prevista:", qualidade_prevista[0])