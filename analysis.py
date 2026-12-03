"""AI-assisted CMP6202 study starter, generated with ChatGPT (OpenAI, 3 Dec 2026).
Reproduce and verify before submitting. Data: https://plotnine.org/reference/diamonds.html
Model selection: https://scikit-learn.org/stable/modules/grid_search.html
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
CAT=['cut','color','clarity']; NUM=['carat','depth','table','x','y','z']; SEED=42

REDUCED = ['carat', 'depth', 'table']
GROUP_COLS = REDUCED + CAT

def profile_groups(features):
    """Group by the smallest predictor set, excluding price."""
    return pd.util.hash_pandas_object(features[GROUP_COLS], index=False).to_numpy()

def check_disjoint(left, right):
    if set(left) & set(right):
        raise ValueError('Reduced predictor profiles overlap')

def checked_cv(X, y, groups):
    """Check that no reduced profile crosses any validation boundary."""
    cv = GroupKFold(n_splits=5)
    for tr, va in cv.split(X, y, groups):
        check_disjoint(groups[tr], groups[va])
    return cv

def save(name):
    plt.tight_layout(); plt.savefig(OUT/(name+'.png'),dpi=160); plt.close()

def pipe(model,nums=NUM):
    prep=ColumnTransformer([('num',StandardScaler(),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    return Pipeline([('prep',prep),('model',model)])

def metrics(y,p):
    return [mean_absolute_error(y,p),root_mean_squared_error(y,p),r2_score(y,p)]

def training_eda(train, a, c):
    """Save descriptive outputs using training records only."""
    corr=train.select_dtypes('number').corr(); corr.to_csv(OUT/'correlations.csv'); train.describe().to_csv(OUT/'summary.csv')
    train.groupby('cut').price.agg(['count','median','mean']).to_csv(OUT/'cut_summary.csv')
    plt.figure(figsize=(7,3.3)); plt.hist(c,bins=30,edgecolor='white'); plt.xlabel('Price (USD)'); plt.ylabel('Count'); plt.title('Training price distribution'); save('distribution')
    plt.figure(figsize=(7,3.3)); plt.scatter(a.carat,c,s=8,alpha=.35); plt.xlabel('Carat'); plt.ylabel('Price (USD)'); plt.title('Carat and price: training set'); save('scatter')
    plt.figure(figsize=(6,4.4)); plt.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1); plt.xticks(range(len(corr)),corr.columns,rotation=40,ha='right'); plt.yticks(range(len(corr)),corr.columns); plt.colorbar(label='Pearson r')
    for i in range(len(corr)):
        for j in range(len(corr)): plt.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    plt.title('Training numerical correlations'); save('correlation')

def fit_models(a, c, train_groups):
    """Fit all candidates on identical checked folds; do not access test data."""
    cv = checked_cv(a, c, train_groups)
    forest=lambda:RandomForestRegressor(n_estimators=24,random_state=SEED,n_jobs=1)
    logridge=TransformedTargetRegressor(regressor=Ridge(),func=np.log1p,inverse_func=np.expm1)
    grid={'model__max_depth':[10,None],'model__min_samples_leaf':[1,5]}
    specs={'Dummy':(pipe(DummyRegressor(strategy='median')),{}),'Ridge baseline':(pipe(Ridge(alpha=1)),{}),'Forest baseline':(pipe(forest()),{}),'Log-Ridge tuned':(pipe(logridge),{'model__regressor__alpha':[.1,1,10,100]}),'Forest tuned':(pipe(forest()),grid),'Forest reduced':(pipe(forest(),['carat','depth','table']),grid)}
    rows=[]; models={}
    for name,(p,g) in specs.items():
        s=GridSearchCV(p,g,cv=cv,scoring='neg_mean_absolute_error',n_jobs=1,refit=True,error_score='raise'); s.fit(a,c,groups=train_groups); models[name]=s
        res=pd.DataFrame(s.cv_results_); res.to_csv(OUT/(name.replace(' ','_')+'_cv.csv'),index=False)
        rows.append([name,-s.best_score_,res.loc[s.best_index_,'std_test_score'],str(s.best_params_),*metrics(c,s.predict(a))])
    return rows, models

def main():
    raw=pd.read_csv(ROOT/'data'/'diamonds.csv'); assert raw.shape==(53940,10); assert raw.isna().sum().sum()==0
    dedup=raw.drop_duplicates(); valid=dedup[(dedup[['x','y','z','carat','price']]>0).all(axis=1)]
    data=valid.sample(n=5000,random_state=SEED).reset_index(drop=True)
    X=data.drop(columns='price'); y=data.price
    # Keep identical feature profiles in the same split and fold.
    groups=profile_groups(X)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups))
    check_disjoint(groups[tr], groups[te])
    a,b,c,d=X.iloc[tr],X.iloc[te],y.iloc[tr],y.iloc[te]; train=data.iloc[tr]
    train.to_csv(OUT/'training.csv',index=False); data.iloc[te].to_csv(OUT/'test.csv',index=False)
    training_eda(train, a, c)
    rows, models = fit_models(a, c, groups[tr])
    # Model selection is based on CV only, before the test set is scored.
    best=min(rows,key=lambda r:r[1])[0]
    for r in rows: r.extend(metrics(d,models[r[0]].predict(b)))
    scores=pd.DataFrame(rows,columns=['model','CV_MAE','CV_SD','params','train_MAE','train_RMSE','train_R2','test_MAE','test_RMSE','test_R2']); scores.to_csv(OUT/'metrics.csv',index=False)
    pred=models[best].predict(b); residual=d-pred; pd.DataFrame({'actual':d,'prediction':pred,'residual':residual}).to_csv(OUT/'predictions.csv',index=False)
    plt.figure(figsize=(8,3.8)); x=np.arange(len(scores)); plt.bar(x-.2,scores.CV_MAE,.4,label='CV MAE'); plt.bar(x+.2,scores.test_MAE,.4,label='Test MAE'); plt.xticks(x,scores.model,rotation=25,ha='right'); plt.ylabel('MAE (USD)'); plt.legend(); plt.title('Model comparison'); save('comparison')
    plt.figure(figsize=(7,3.5)); plt.scatter(d,pred,s=12,alpha=.45); lim=[0,max(d.max(),pred.max())]; plt.plot(lim,lim,'k--'); plt.xlabel('Actual price (USD)'); plt.ylabel('Predicted price (USD)'); plt.title(best+' – held-out predictions'); save('predictions')
    pi=permutation_importance(models[best],b,d,n_repeats=5,random_state=SEED,scoring='neg_mean_absolute_error',n_jobs=1)
    imp=pd.Series(pi.importances_mean,index=X.columns).sort_values(); imp.to_csv(OUT/'importance.csv',header=['MAE increase']); plt.figure(figsize=(7,3.5)); imp.plot.barh(); plt.xlabel('Increase in MAE after permutation (USD)'); plt.title('Held-out feature importance'); save('importance')
    pd.DataFrame({'band':pd.qcut(d,4,duplicates='drop'),'absolute_error':abs(residual),'residual':residual}).groupby('band',observed=True).agg(['count','mean']).to_csv(OUT/'error_by_price.csv')
    facts={'raw':len(raw),'duplicates':int(raw.duplicated().sum()),'invalid':len(dedup)-len(valid),'eligible':len(valid),'sample':len(data),'train':len(tr),'test':len(te),'best':best,'median':float(c.median()),'mean':float(c.mean()),'max_y':float(a.y.max()),'max_z':float(a.z.max()),'min':int(c.min()),'max':int(c.max()),'repeated_profiles':int(X.duplicated().sum()),'repeated_reduced_profiles':int(X[GROUP_COLS].duplicated().sum()),'reduced_overlap':len(set(groups[tr]) & set(groups[te]))}
    (OUT/'facts.json').write_text(json.dumps(facts,indent=2)); print(json.dumps(facts,indent=2)); print(scores.to_string(index=False))
if __name__=='__main__': main()
