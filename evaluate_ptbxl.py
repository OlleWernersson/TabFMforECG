import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

INPUT = 'data/ptbxl_mimic_seed0_features.csv'
DICTIONARY = 'data/ptbxl_label_dictionary.csv'
MODEL = 'xgboost'  # 'logreg', 'xgboost', 'tabpfn3', 'tabfm'
FEATURE_SET = 'full37'  # 'latent32' or 'full37'
DEVICE = 'cpu'
TABPFN_CHECKPOINT = 'tabpfn-v3-classifier-v3_default.ckpt'
EXTRA_FEATURES = ['rr_mean_s', 'rr_std_s', 'rr_rmssd_s', 'morph_variability_mean', 'morph_variability_max']
warnings.filterwarnings('ignore', message='Setting penalty=None will ignore the C and l1_ratio parameters', category=UserWarning)

def make_targets(data, dictionary):
    all_labels = data[dictionary['scp_code']]
    tasks = {'all': all_labels}
    for task, flag in [('diagnostic', 'is_diagnostic'), ('form', 'is_form'), ('rhythm', 'is_rhythm')]:
        tasks[task] = all_labels[dictionary.loc[dictionary[flag] == 1, 'scp_code']]
    for task, group in [('subdiag', 'diagnostic_subclass'), ('superdiag', 'diagnostic_superclass')]:
        tasks[task] = pd.DataFrame({name: all_labels[dictionary.loc[(dictionary['is_diagnostic'] == 1) & (dictionary[group] == name), 'scp_code']].max(axis=1) for name in dictionary[group].dropna().unique()})
    return tasks

def make_model():
    if MODEL == 'logreg':
        return LogisticRegression(C=np.inf, solver='lbfgs', max_iter=2000)
    if MODEL == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=1000, learning_rate=0.025, max_depth=5, subsample=0.8, objective='binary:logistic', eval_metric='logloss', tree_method='hist', device=DEVICE, random_state=0, n_jobs=4)
    if MODEL == 'tabpfn3':
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(model_path=TABPFN_CHECKPOINT, device=DEVICE)
    if MODEL == 'tabfm':
        import tabfm
        model = tabfm.tabfm_v1_0_0_pytorch.load(model_type='classification').to(DEVICE)
        model.eval()
        return tabfm.TabFMClassifier(model=model, n_estimators=2)
    raise ValueError(f'Unknown model: {MODEL}')

def main():
    data = pd.read_csv(INPUT)
    dictionary = pd.read_csv(DICTIONARY)
    features = [f'latent_mu_{i:02d}' for i in range(32)]
    if FEATURE_SET == 'full37':
        features += EXTRA_FEATURES
    X = data[features].to_numpy(dtype=np.float32)
    folds = data['strat_fold'].to_numpy()
    model = make_model()
    for task, targets in make_targets(data, dictionary).items():
        y = targets.to_numpy(dtype=np.uint8)
        has_label = y.sum(axis=1) > 0
        train_mask = np.isin(folds, range(1, 9)) & has_label
        test_mask = (folds == 10) & has_label
        X_train, X_test = X[train_mask], X[test_mask]
        if MODEL == 'logreg':
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        if MODEL == 'tabfm':
            X_train = pd.DataFrame(X_train, columns=features)
            X_test = pd.DataFrame(X_test, columns=features)
        y_train, y_test = y[train_mask], y[test_mask]
        scores = []
        for i in range(y.shape[1]):
            model.fit(X_train, y_train[:, i])
            probability = model.predict_proba(X_test)[:, 1]
            if np.unique(y_test[:, i]).size == 2:
                scores.append(roc_auc_score(y_test[:, i], probability))
        print(f'{task}: Macro-AUROC = {np.mean(scores):.4f}')

if __name__ == '__main__':
    main()
