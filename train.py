# %%
import pandas as pd
from sklearn import model_selection
from sklearn import tree
import matplotlib.pyplot as plt
from feature_engine import discretisation, encoding
from sklearn import ensemble
from sklearn import pipeline
from sklearn import metrics

df = pd.read_csv("archive/abt_churn.csv")
df

# %%
#--------SAMPLE--------
oot = df[df["dtRef"] == df["dtRef"].max()]
oot

# %%
df_train = df[df["dtRef"] < df["dtRef"].max()]
df_train.shape
# %%
features = df_train.columns[2:-1]
target = "flagChurn"

X, y = df_train[features], df_train[target]

# %%


X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y,
                                                                     random_state=42,
                                                                       test_size=0.2,
                                                                       stratify=y)
print(f"general rate: {y.mean()}\ntrain rate: {y_train.mean()}\ntest rate: {y_test.mean()}")

