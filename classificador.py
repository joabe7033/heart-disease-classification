import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

print("Carregando e processando dados do Heart Disease (Cleveland)...")

colunas = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num'
]

try:
    df = pd.read_csv("heart disease/processed.cleveland.data", names=colunas, na_values="?")
except FileNotFoundError:
    print("ERRO: Arquivo 'processed.cleveland.data' não encontrado na pasta 'heart disease'.")
    exit()

df = df.dropna()

X = df.drop(columns=['num'])
y_raw = df['num']

y = y_raw.apply(lambda x: 1 if x > 0 else 0)

print(f"Dados carregados! {len(df)} pacientes válidos.")
print(f"Distribuição: {y.value_counts().to_dict()} (0=Saudável, 1=Doente)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("\nTreinando Árvore de Decisão...")

tree_model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
tree_model.fit(X_train, y_train)

y_pred = tree_model.predict(X_test)

acuracia = accuracy_score(y_test, y_pred)

print("-" * 40)
print(f"ACURÁCIA DO MODELO: {acuracia:.2%}")
print("-" * 40)

print("Gerando Matriz de Confusão...")
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Saudável', 'Doente'])

disp.plot(cmap='Blues')
plt.title("Matriz de Confusão - Heart Disease")
plt.savefig('matriz.png')
plt.show()

print("\n--- Teste com Novos Pacientes (Simulação) ---")

novos_pacientes = [
    # Paciente A: 35 anos, Colesterol baixo, sem dor no peito (Provável Saudável)
    [35, 1, 1, 120, 190, 0, 1, 170, 0, 0.0, 2, 0, 3],
    
    # Paciente B: 65 anos, Angina, Colesterol alto, Vasos coloridos (Provável Doente)
    [65, 1, 4, 140, 260, 1, 0, 110, 1, 2.5, 2, 2, 7]
]

novos_pacientes_df = pd.DataFrame(novos_pacientes, columns=X.columns)

predicoes = tree_model.predict(novos_pacientes_df)

probs = tree_model.predict_proba(novos_pacientes_df)

print("Resultados da Classificação:")
for i, (pred, prob) in enumerate(zip(predicoes, probs)):
    status = "DOENTE (Risco Cardíaco)" if pred == 1 else "SAUDÁVEL"
    print(f"\nPaciente {i+1}:")
    print(f"  - Classificação: {status}")
    print(f"  - Probabilidade: {prob[0]:.1%} Saudável vs {prob[1]:.1%} Doente")
    print(f"  - Dados: {novos_pacientes[i]}")