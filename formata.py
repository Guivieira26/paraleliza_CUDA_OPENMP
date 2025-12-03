import pandas as pd

# Lê o CSV original
df = pd.read_csv("airline_data.csv")

# Detecta automaticamente a coluna de atraso (case-insensitive)
delay_column = [c for c in df.columns if "arr_delay" in c.lower()][0]
print(f"Usando coluna de atraso: {delay_column}")

# Garante que é numérica
df[delay_column] = pd.to_numeric(df[delay_column], errors="coerce").fillna(0)

# Cria a classe-alvo (Delayed se atraso > 15 min)
df["Class"] = df[delay_column].apply(lambda x: "Delayed" if x > 360 else "OnTime")

# Seleciona colunas relevantes
cols = [c for c in ["month", "carrier", "airport", "arr_delay", "weather_delay", "nas_delay", "Class"] if c in df.columns]
df = df[cols]

# Discretiza colunas numéricas
for col in ["arr_delay", "weather_delay", "nas_delay"]:
    if col in df.columns:
        df[col] = pd.cut(
            df[col],
            bins=[-999, 0, 15, 60, 180, 10000],
            labels=["no_delay", "short", "medium", "long", "very_long"]
        )
        # Converte para string para permitir fillna sem erro
        df[col] = df[col].astype(str)

# Agora podemos preencher NaN com segurança
df = df.fillna("unknown")

# Divide em treino e teste
train = df.sample(frac=0.95, random_state=42)
test = df.drop(train.index)

# Forçar codificação e remover caracteres invisíveis do cabeçalho
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace('\r', '', regex=False)


# Salva nos formatos exigidos pelo decision_tree.cpp
train.to_csv("dt_train.txt", sep="\t", index=False)
test.drop(columns=["Class"]).to_csv("dt_test.txt", sep="\t", index=False)
test.to_csv("dt_test_with_labels.txt", sep="\t", index=False)

print("✅ Arquivos gerados: dt_train.txt e dt_test.txt")
