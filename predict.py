# %%
#import model
import pandas as pd

model_df = pd.read_pickle("model.pkl")
model_df
# %%
#import "new" dataframe
df = pd.read_csv("archive/abt_churn.csv")
sample = df[df["dtRef"] == df["dtRef"].max()].sample(3)
sample = sample.drop('flagChurn', axis=1)
sample
# %%
#prediction
predict = model_df["model"].predict_proba(sample[model_df["features"]])[:,1]
sample['proba'] = predict
sample
