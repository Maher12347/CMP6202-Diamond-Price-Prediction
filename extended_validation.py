"""Supplementary AI-assisted experiment (ChatGPT, 3 Dec 2026).
Reproduce and verify. The original holdout has been viewed, so select on
original training folds and compare on a fresh disjoint audit sample.
"""
from pathlib import Path
import json
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV, GroupShuffleSplit
from analysis import pipe, metrics, SEED, CAT, profile_groups, checked_cv, check_disjoint
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
REDUCED = ['carat', 'depth', 'table']

def main():
    # Recreate the original split from the raw data.
    raw = pd.read_csv(ROOT / 'data' / 'diamonds.csv')
    clean = raw.drop_duplicates()
    clean = clean[(clean[['x','y','z','carat','price']] > 0).all(axis=1)]
    sample = clean.sample(n=5000, random_state=SEED)
    x = sample.drop(columns='price').reset_index(drop=True)
    y = sample.price.reset_index(drop=True)
    groups = profile_groups(x)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(x, y, groups))
    check_disjoint(groups[tr], groups[te])
    xtr, ytr = x.iloc[tr], y.iloc[tr]
    # Exclude any reduced feature profile seen in either original partition.
    previous_audit = pd.read_csv(ROOT / 'data' / 'previous_audit.csv')
    used = set(profile_groups(sample)) | set(profile_groups(previous_audit))
    eligible = clean.loc[~pd.Series(profile_groups(clean), index=clean.index).isin(used)]
    audit = eligible.sample(n=1000, random_state=2027)
    check_disjoint(profile_groups(audit), used)
    cv = checked_cv(xtr, ytr, groups[tr])
    # Twelve candidates: depth, leaf size, feature subsampling and ensemble size.
    grid = [
        {'model__n_estimators':[64], 'model__max_depth':[12,None], 'model__min_samples_leaf':[1,3], 'model__max_features':[0.7,1.0]},
        {'model__n_estimators':[128], 'model__max_depth':[None], 'model__min_samples_leaf':[1,3], 'model__max_features':[0.7,1.0]}
    ]
    model = RandomForestRegressor(random_state=SEED, n_jobs=1)
    search = GridSearchCV(pipe(model, REDUCED), grid, cv=cv,
                          scoring='neg_mean_absolute_error', n_jobs=3, refit=True, error_score='raise')
    search.fit(xtr, ytr, groups=groups[tr])
    results = pd.DataFrame(search.cv_results_)
    results.to_csv(OUT/'extended_cv.csv',index=False)
    # Evaluate both fixed configurations on the same new audit rows.
    original = pipe(RandomForestRegressor(n_estimators=24,random_state=SEED,n_jobs=1),REDUCED)
    original.fit(xtr,ytr)
    from sklearn.model_selection import cross_val_score
    baseline_cv = -cross_val_score(original, xtr, ytr, groups=groups[tr], cv=cv, scoring="neg_mean_absolute_error", n_jobs=1)
    rows = []
    for name, estimator in [('Original reduced forest',original),('Extended reduced forest',search.best_estimator_)]:
        rows.append([name,*metrics(ytr,estimator.predict(xtr)),*metrics(audit.price,estimator.predict(audit.drop(columns='price')))])
    scores = pd.DataFrame(rows,columns=['model','train_MAE','train_RMSE','train_R2','audit_MAE','audit_RMSE','audit_R2'])
    scores.to_csv(OUT/'extended_audit_metrics.csv',index=False)
    audit.to_csv(OUT/'extended_audit.csv',index=False)
    summary = {'baseline_cv_MAE':float(baseline_cv.mean()),'baseline_cv_SD':float(baseline_cv.std()),'candidates':len(results),'folds':5,'best_params':search.best_params_,'cv_MAE':-search.best_score_,'cv_SD':float(results.loc[search.best_index_,'std_test_score']),'audit_rows':len(audit),'eligible_audit_rows':len(eligible)}
    (OUT/'extended_facts.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); print(scores.to_string(index=False))

if __name__ == '__main__':
    main()
