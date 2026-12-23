#!/usr/bin/env python3
"""Generate scikit-learn 1.10.0 compatibility fixtures for Boostree.

Run with:
    PYTHONPATH=<deps> python testdata/sklearn110/generate.py
Requires scikit-learn==1.10.0 and numpy>=2.0.
"""
import os
import pickle

import numpy as np

from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier

OUT = os.path.dirname(os.path.abspath(__file__))


def save_case(name, model, X, protocol=4, margin=None, proba=None, predict=None):
    path = os.path.join(OUT, name + ".model")
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=protocol)
    np.savetxt(os.path.join(OUT, name + ".x.tsv"), X, delimiter="\t", fmt="%.17g")
    if margin is not None:
        np.savetxt(os.path.join(OUT, name + ".margin.tsv"), np.atleast_2d(margin).T if np.ndim(margin) == 1 else margin,
                   delimiter="\t", fmt="%.17g")
    if proba is not None:
        np.savetxt(os.path.join(OUT, name + ".proba.tsv"), np.atleast_2d(proba), delimiter="\t", fmt="%.17g")
    if predict is not None:
        np.savetxt(os.path.join(OUT, name + ".predict.tsv"), np.atleast_2d(predict).T, delimiter="\t", fmt="%.17g")


def main():
    # 1. GBDT binary with NaN values
    X, y = make_classification(
        n_samples=160, n_features=6, n_informative=4, n_redundant=0,
        n_clusters_per_class=1, class_sep=1.5, random_state=42,
    )
    X = X.astype(np.float64)
    X_test = np.vstack([X[:20], X[40:50]])
    clf = GradientBoostingClassifier(
        n_estimators=4, max_depth=2, learning_rate=0.2, random_state=7,
    ).fit(X, y)
    save_case("gbdt_binary_p4", clf, X_test, protocol=4,
              margin=clf.decision_function(X_test), proba=clf.predict_proba(X_test))
    save_case("gbdt_binary_p0", clf, X_test, protocol=0,
              margin=clf.decision_function(X_test), proba=clf.predict_proba(X_test))
    save_case("gbdt_binary_p5", clf, X_test, protocol=5,
              margin=clf.decision_function(X_test), proba=clf.predict_proba(X_test))

    # 2. GBDT multiclass with NaN
    Xm, ym = make_classification(
        n_samples=180, n_features=6, n_informative=4, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, random_state=11,
    )
    Xm = Xm.astype(np.float64)
    Xm_test = np.vstack([Xm[:15], Xm[50:60]])
    clf_mc = GradientBoostingClassifier(
        n_estimators=3, max_depth=2, learning_rate=0.15, random_state=5,
    ).fit(Xm, ym)
    save_case("gbdt_multiclass_p4", clf_mc, Xm_test, protocol=4,
              margin=clf_mc.decision_function(Xm_test), proba=clf_mc.predict_proba(Xm_test))

    # 3. GBDT regression (squared error) with NaN and init="zero"
    Xr, yr = make_regression(n_samples=140, n_features=5, n_informative=3, noise=0.1, random_state=3)
    Xr = Xr.astype(np.float64)
    Xr_test = np.vstack([Xr[:16], Xr[30:40]])
    reg = GradientBoostingRegressor(n_estimators=3, max_depth=2, learning_rate=0.1, random_state=4).fit(Xr, yr)
    save_case("gbdt_regressor_p4", reg, Xr_test, protocol=4, predict=reg.predict(Xr_test))
    reg_zero = GradientBoostingRegressor(n_estimators=2, max_depth=2, init="zero", random_state=4).fit(Xr, yr)
    save_case("gbdt_regressor_zero_p4", reg_zero, Xr_test, protocol=4, predict=reg_zero.predict(Xr_test))

    # 4. GBDT exponential loss
    clf_exp = GradientBoostingClassifier(
        n_estimators=3, max_depth=2, loss="exponential", random_state=6,
    ).fit(X, y)
    save_case("gbdt_exponential_p4", clf_exp, X_test, protocol=4,
              margin=clf_exp.decision_function(X_test), proba=clf_exp.predict_proba(X_test))

    # 5. GBDT early stopping (actual n_estimators_ may be < n_estimators)
    clf_es = GradientBoostingClassifier(
        n_estimators=30, max_depth=2, n_iter_no_change=2, validation_fraction=0.2,
        random_state=9,
    ).fit(X, y)
    save_case("gbdt_early_stopping_p4", clf_es, X_test, protocol=4,
              margin=clf_es.decision_function(X_test), proba=clf_es.predict_proba(X_test))

    # 6. Categorical DecisionTree / ExtraTree / RandomForest / ExtraTrees
    rng = np.random.RandomState(0)
    Xc = np.zeros((240, 3), dtype=np.float64)
    cat = rng.randint(0, 4, 240)
    Xc[:, 0] = cat
    Xc[:, 1] = rng.randn(240)
    Xc[:, 2] = rng.randn(240)
    yc = np.where(np.isin(cat, [0, 2]), 1, 0)
    Xc_test = Xc[:25].copy()
    Xc_test[2, 0] = 99  # unknown category -> NaN path

    dt = DecisionTreeClassifier(
        max_depth=3, random_state=0, categorical_features=[0],
    ).fit(Xc, yc)
    save_case("tree_classifier_cat_p4", dt, Xc_test, protocol=4,
              proba=dt.predict_proba(Xc_test), predict=dt.predict(Xc_test))

    et = ExtraTreeClassifier(
        max_depth=4, random_state=0, categorical_features=[0],
    ).fit(Xc, yc)
    save_case("extra_tree_classifier_cat_hash_p4", et, Xc_test, protocol=4,
              proba=et.predict_proba(Xc_test))

    rf = RandomForestClassifier(
        n_estimators=3, max_depth=3, random_state=2, categorical_features=[0],
    ).fit(Xc, yc)
    save_case("rf_classifier_cat_p4", rf, Xc_test, protocol=4,
              proba=rf.predict_proba(Xc_test))

    erf = ExtraTreesClassifier(
        n_estimators=3, max_depth=3, random_state=2, categorical_features=[0],
    ).fit(Xc, yc)
    save_case("extra_trees_classifier_cat_p4", erf, Xc_test, protocol=4,
              proba=erf.predict_proba(Xc_test))

    Xnan = Xr.copy()
    Xnan[::9, 1] = np.nan
    Xnan_test = Xr_test.copy()
    Xnan_test[1, 1] = np.nan
    dt_nan = DecisionTreeRegressor(max_depth=2, random_state=1).fit(Xnan, yr)
    save_case("dt_regressor_nan_p4", dt_nan, Xnan_test, protocol=4, predict=dt_nan.predict(Xnan_test))

    rf_mc = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=4).fit(Xm, ym)
    save_case("rf_multiclass_p4", rf_mc, Xm_test, protocol=4, proba=rf_mc.predict_proba(Xm_test))

    rtr = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=2).fit(Xr, yr)
    save_case("rf_regressor_p4", rtr, Xr_test, protocol=4, predict=rtr.predict(Xr_test))
    ertr = ExtraTreesRegressor(n_estimators=3, max_depth=2, random_state=2).fit(Xr, yr)
    save_case("extra_trees_regressor_p4", ertr, Xr_test, protocol=4, predict=ertr.predict(Xr_test))

    # 7. HistGradientBoosting classifier (binary + categorical) and regression
    Xh = X.copy()
    Xh[3, 1] = np.nan
    Xh[17, 4] = np.nan
    Xh_test = X_test.copy()
    Xh_test[1, 3] = np.nan
    hgb = HistGradientBoostingClassifier(
        max_iter=3, max_depth=2, learning_rate=0.2, random_state=3,
    ).fit(Xh, y)
    save_case("hgb_classifier_p4", hgb, Xh_test, protocol=4,
              margin=hgb.decision_function(Xh_test), proba=hgb.predict_proba(Xh_test))

    hgb_cat = HistGradientBoostingClassifier(
        max_iter=3, max_depth=2, learning_rate=0.2, random_state=3,
        categorical_features=[0],
    ).fit(Xc, yc)
    save_case("hgb_classifier_cat_p4", hgb_cat, Xc_test, protocol=4,
              margin=hgb_cat.decision_function(Xc_test), proba=hgb_cat.predict_proba(Xc_test))

    Xc2 = Xc.copy()
    Xc2[:, 2] = rng.randint(0, 3, 240)
    yc2 = ((np.isin(cat, [0, 2]) ^ (Xc2[:, 2] == 1))).astype(int)
    Xc2_test = Xc2[:25].copy()
    Xc2_test[4, 2] = 77
    hgb_cat2 = HistGradientBoostingClassifier(
        max_iter=3, max_depth=2, learning_rate=0.2, random_state=5,
        categorical_features=[0, 2],
    ).fit(Xc2, yc2)
    save_case("hgb_classifier_cat2_p4", hgb_cat2, Xc2_test, protocol=4,
              margin=hgb_cat2.decision_function(Xc2_test), proba=hgb_cat2.predict_proba(Xc2_test))

    hgb_mc = HistGradientBoostingClassifier(
        max_iter=2, max_depth=2, learning_rate=0.2, random_state=3,
    ).fit(Xm, ym)
    save_case("hgb_multiclass_p4", hgb_mc, Xm_test, protocol=4,
              margin=hgb_mc.decision_function(Xm_test), proba=hgb_mc.predict_proba(Xm_test))

    y_pos = np.abs(yr) + 0.5
    Xrh = Xr.copy()
    Xrh[7, 0] = np.nan
    Xrh_test = Xr_test.copy()
    Xrh_test[2, 1] = np.nan
    hgb_reg = HistGradientBoostingRegressor(
        loss="poisson", max_iter=3, max_depth=2, learning_rate=0.1, random_state=3,
    ).fit(Xrh, y_pos)
    save_case("hgb_regressor_poisson_p4", hgb_reg, Xrh_test, protocol=4,
              margin=hgb_reg._raw_predict(Xrh_test).ravel(), predict=hgb_reg.predict(Xrh_test))

    y_mult = np.abs(yr) + 0.5
    hgb_reg_lin = HistGradientBoostingRegressor(
        max_iter=3, max_depth=2, learning_rate=0.1, random_state=3,
    ).fit(Xr, y_mult)
    save_case("hgb_regressor_linear_p4", hgb_reg_lin, Xr_test, protocol=4,
              margin=hgb_reg_lin._raw_predict(Xr_test).ravel(), predict=hgb_reg_lin.predict(Xr_test))

    print("generated fixtures in", OUT)


if __name__ == "__main__":
    main()

def generate_bench():
    """Generate larger models used by Go benchmarks."""
    rng = np.random.RandomState(123)
    Xb = rng.randn(400, 12).astype(np.float64)
    yb = (Xb[:, 0] + 0.7 * Xb[:, 3] - 0.5 * Xb[:, 5] + 0.2 * rng.randn(400) > 0).astype(int)
    gb = GradientBoostingClassifier(
        n_estimators=60, max_depth=3, learning_rate=0.05, random_state=1,
    ).fit(Xb, yb)
    with open(os.path.join(OUT, "bench_gbdt.model"), "wb") as f:
        pickle.dump(gb, f, protocol=4)
    rf = RandomForestClassifier(
        n_estimators=32, max_depth=4, random_state=1,
    ).fit(Xb, yb)
    with open(os.path.join(OUT, "bench_rf.model"), "wb") as f:
        pickle.dump(rf, f, protocol=4)
    hgb = HistGradientBoostingClassifier(
        max_iter=40, max_depth=3, max_leaf_nodes=15, learning_rate=0.1, random_state=1,
    ).fit(Xb, yb)
    with open(os.path.join(OUT, "bench_hgb.model"), "wb") as f:
        pickle.dump(hgb, f, protocol=4)
    print("generated benchmark models in", OUT)


if __name__ == "__main__" and os.environ.get("BOOSTREE_GENERATE_BENCH"):
    generate_bench()
