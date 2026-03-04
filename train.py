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

# %%
#--------EXPLORE(EDA)--------
# explore missings
X_train.isna().sum().sort_values(ascending=False)
df_analise = X_train.copy()
df_analise[target] = y_train
sumario = df_analise.groupby(by=target).agg(["mean", "median"]).T
sumario

# %%
X_train.hist(figsize=(20,18))
plt.show()

"""Analysis of the distributions shows that most variables exhibit strong positive skewness,
with a concentration of low-activity customers and few customers with very high values.
These extreme values ​​do not represent errors, but rather high-value customers,
which justifies the use of tree-based models and the application of supervised discretization."""
# %%
#analyze the difference in means and medians between those who did not leave and those who did leave
#allows us to understand which variables are most significant
sumario["diff_abs"] = sumario[0] - sumario[1]
sumario["diff_rel"] = sumario[0] / sumario[1]
sumario_org = sumario.sort_values(by=["diff_rel"], ascending=False)
sumario_org.head(20) 
# %%
# The decision tree agrees with the classification of the differences.


arvore = tree.DecisionTreeClassifier(random_state=42)


arvore.fit(X_train, y_train)



feature_importances = pd.Series(arvore.feature_importances_, index=X_train.columns).sort_values(ascending=False).reset_index()
feature_importances["acum"]=feature_importances[0].cumsum()
feature_importances

# %%
arvore_grafico = tree.DecisionTreeClassifier(random_state=42, max_depth=5)
arvore_grafico.fit(X_train, y_train)
plt.figure(dpi=400, figsize=[4, 4])
tree.plot_tree(arvore_grafico, feature_names=X_train.columns, filled=True, class_names=[str(i) for i in arvore.classes_])

# %%
#--------MODIFY--------
#bringing together the best features

best_features = feature_importances[(feature_importances["acum"] < 0.96)]["index"].tolist()
best_features
# %%


#MODIFYING SCALES - discretization

tree_discretization = discretisation.DecisionTreeDiscretiser(variables=best_features, regression=False, cv=3, bin_output='bin_number')


# %%

# one hot
onehot = encoding.OneHotEncoder(variables=best_features, ignore_format=True)


# %%
#--------MODEL--------

model = ensemble.RandomForestClassifier(random_state=42, min_samples_leaf=20, n_jobs=2, n_estimators=500)


params = {"min_samples_leaf": [15, 20, 25, 30, 50], 
          "n_estimators": [100, 200, 500, 1000],
          "criterion": ['gini', 'entropy', 'log_loss']}

grid = model_selection.GridSearchCV(model, params, cv=3, scoring="roc_auc", verbose=4)


model_pipeline = pipeline.Pipeline(steps=[("Discretizar", tree_discretization),
                                          ("Onehot", onehot),
                                          ("Grid", grid)])


model_pipeline.fit(X_train[best_features], y_train)

# %%

#--------ASSESS--------



y_train_predict = model_pipeline.predict(X_train[best_features])

y_train_proba = model_pipeline.predict_proba(X_train[best_features])[:,1]


acc_train = metrics.accuracy_score(y_train, y_train_predict)
auc_train = metrics.roc_auc_score(y_train,y_train_proba)
roc_train = metrics.roc_curve(y_train, y_train_proba)

print(f"Training accuracy: {acc_train}\n training AUC: {auc_train}")

# %%

y_test_predict = model_pipeline.predict(X_test[best_features])
y_test_proba = model_pipeline.predict_proba(X_test[best_features])[:,1]


acc_test = metrics.accuracy_score(y_test, y_test_predict)
auc_test = metrics.roc_auc_score(y_test, y_test_proba)
roc_test = metrics.roc_curve(y_test, y_test_proba)

print(f"Testing accuracy: {acc_test}\n Testing AUC: {auc_test}")

# %%


y_oot_predict = model_pipeline.predict(oot[best_features])
y_oot_proba = model_pipeline.predict_proba(oot[best_features])[:,1]


acc_oot = metrics.accuracy_score(oot[target],y_oot_predict)
auc_oot = metrics.roc_auc_score(oot[target], y_oot_proba)
roc_oot = metrics.roc_curve(oot[target], y_oot_proba)

print(f"oot accuracy: {acc_oot}\n oot AUC: {auc_oot}")

# %%

plt.plot(roc_train[0], roc_train[1])
plt.plot(roc_test[0], roc_test[1])
plt.plot(roc_oot[0], roc_oot[1])
plt.grid(True)
plt.title("ROC curve")
plt.legend([f"train: {auc_train*100:.2f}", f"test: {auc_test*100:.2f}", f"out of time{auc_oot*100:.2f}"])
plt.ylabel("sensibilidade")
plt.xlabel("1 - especificidade")
# %%

model_df = pd.Series({"model": model_pipeline, "features": best_features})

model_df.to_pickle("model.pkl")
model_df