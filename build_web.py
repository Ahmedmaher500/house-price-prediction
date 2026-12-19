import json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
df = pd.read_csv("houses.csv")
LOCS = sorted(df.location.unique()); FIN = ["Basic","Semi","Lux"]
NUM = ["area_m2","bedrooms","bathrooms","floor","age_years","parking","elevator"]
def enc(d):
    X = [(d.location==l).astype(int) for l in LOCS] + [(d.finishing==f).astype(int) for f in FIN] + [d[c] for c in NUM]
    return np.column_stack(X)
X, y = enc(df), df.price_egp.values
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42)
rf = RandomForestRegressor(n_estimators=40,max_depth=12,min_samples_leaf=5,random_state=42,n_jobs=-1).fit(Xtr,ytr)
p = rf.predict(Xte)
met = dict(mae=mean_absolute_error(yte,p), rmse=float(np.sqrt(mean_squared_error(yte,p))), r2=r2_score(yte,p))
names = [f"Location: {l}" for l in LOCS]+[f"Finishing: {f}" for f in FIN]+["Area","Bedrooms","Bathrooms","Floor","Age","Parking","Elevator"]
imp = sorted(zip(names, rf.feature_importances_), key=lambda t:-t[1])[:8]
trees = [dict(f=t.tree_.feature.tolist(), t=[round(float(v),3) for v in t.tree_.threshold],
              l=t.tree_.children_left.tolist(), r=t.tree_.children_right.tolist(),
              v=[round(float(v[0][0]),-2) for v in t.tree_.value]) for t in rf.estimators_]
avg = df.groupby("location").price_egp.mean().round(-3).sort_values().to_dict()
rows = df[["location","area_m2","bedrooms","bathrooms","floor","age_years","finishing","parking","elevator","price_egp"]].values.tolist()
rows = [[r[0],int(r[1]),int(r[2]),int(r[3]),int(r[4]),int(r[5]),r[6],int(r[7]),int(r[8]),int(r[9])] for r in rows]
model = dict(rows=rows, trees=trees, locs=LOCS, fin=FIN, met=met, imp=imp, avg=avg)
html = open("template.html").read().replace("__MODEL__", json.dumps(model, separators=(",",":")))
open("/mnt/user-data/outputs/house_price_app.html","w").write(html)
print(met, len(html)/1e6, "MB")
