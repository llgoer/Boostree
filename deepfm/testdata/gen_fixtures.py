"""Generate deterministic DeepFM ONNX fixtures and golden outputs for Go tests.

Model definitions and ONNX export come from testscripts/deepfm_train_export.py.

Run from repository root:
    python deepfm/testdata/gen_fixtures.py
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT_DIR = os.path.join(ROOT, "testscripts")
sys.path.insert(0, SCRIPT_DIR)
import deepfm_train_export as m  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def export_model(name, field_dims, base_dim, app_raw_dim, app_pca_dim, embed_dim,
                 hidden, use_bn, prior_shift, cat_rows, num_rows):
    torch.manual_seed(20261224)
    np.random.seed(20261224)
    rng = np.random.RandomState(20261224)

    if base_dim > 0:
        base_fit = rng.randn(64, base_dim).astype(np.float32)
    else:
        base_fit = None
    if app_raw_dim > 0:
        app_fit = rng.randn(64, app_raw_dim).astype(np.float32)
    else:
        app_fit = None
    num_cfg = m.fit_numeric_preprocessor(base_fit, app_fit, app_pca_dim=app_pca_dim)

    model = m.DeepFM(
        categorical_field_dims=field_dims,
        numeric_dim=base_dim + app_raw_dim,
        embed_dim=embed_dim,
        dnn_hidden_units=hidden,
        dnn_dropout=0.1,
        use_bn=use_bn,
        base_numeric_dim=base_dim,
        app_raw_dim=app_raw_dim,
        app_pca_dim=num_cfg["app_pca_dim"],
        base_mean=num_cfg["base_mean"],
        base_scale=num_cfg["base_scale"],
        app_mean=num_cfg["app_mean"],
        app_components_t=num_cfg["app_components_t"],
        app_out_mean=num_cfg["app_out_mean"],
        app_out_scale=num_cfg["app_out_scale"],
    )
    model.eval()
    if prior_shift:
        model.set_prior_logit_shift(prior_shift)

    sample_cat = np.array(cat_rows, dtype=np.int64).reshape(-1, len(field_dims))
    sample_num = np.array(num_rows, dtype=np.float32).reshape(-1, base_dim + app_raw_dim)
    info = m.export_onnx_models(
        model, OUT_DIR,
        model_name=name,
        n_fields=len(field_dims),
        numeric_dim=base_dim + app_raw_dim,
        sample_cat=sample_cat[:3],
        sample_num=sample_num[:3],
        opset=17,
        layout="both",
    )

    two_path = os.path.join(OUT_DIR, info["two_input"]["file"])
    single_path = os.path.join(OUT_DIR, info["single_input"]["file"])
    sess = ort.InferenceSession(two_path, providers=["CPUExecutionProvider"])
    two_out = sess.run(None, {"x_cat": sample_cat, "x_num": sample_num})[0].reshape(-1)
    sess_s = ort.InferenceSession(single_path, providers=["CPUExecutionProvider"])
    dense = np.concatenate([sample_cat.astype(np.float32), sample_num], axis=1)
    single_out = sess_s.run(None, {sess_s.get_inputs()[0].name: dense})[0].reshape(-1)
    if not np.allclose(two_out, single_out, atol=1e-4):
        raise RuntimeError("two/single input outputs differ")

    return {
        "two_file": os.path.basename(two_path),
        "single_file": os.path.basename(single_path),
        "input_names": ["x_cat", "x_num"],
        "single_input_name": sess_s.get_inputs()[0].name,
        "cat_shape": list(sample_cat.shape),
        "num_shape": list(sample_num.shape),
        "cat": sample_cat.reshape(-1).tolist(),
        "num": sample_num.reshape(-1).tolist(),
        "expected": two_out.tolist(),
    }


def main():
    field_dims = [4, 6, 10]
    base_dim, app_raw_dim = 3, 5
    rng = np.random.RandomState(4242)
    cat = rng.randint(-1, 9, size=(8, len(field_dims)))
    num = rng.randn(8, base_dim + app_raw_dim).astype(np.float32)
    fixtures = {
        "app_bn": export_model(
            "fixture_app_bn", field_dims, base_dim, app_raw_dim, 2, 4, [16, 8],
            True, 0.35, cat.tolist(), num.tolist()),
    }

    field_dims_b = [3, 5]
    rng_b = np.random.RandomState(9898)
    cat_b = rng_b.randint(-1, 4, size=(5, len(field_dims_b)))
    num_b = rng_b.randn(5, 2).astype(np.float32)
    fixtures["base_no_bn"] = export_model(
        "fixture_base_nobn", field_dims_b, 2, 0, 0, 4, [8],
        False, 0.0, cat_b.tolist(), num_b.tolist())

    field_dims_c = [5, 7, 9]
    rng_c = np.random.RandomState(3030)
    cat_c = rng_c.randint(-1, 9, size=(6, len(field_dims_c)))
    num_c = rng_c.randn(6, 4).astype(np.float32)
    fixtures["base_bn"] = export_model(
        "fixture_base_bn", field_dims_c, 4, 0, 0, 4, [12, 6],
        True, 0.0, cat_c.tolist(), num_c.tolist())

    with open(os.path.join(OUT_DIR, "fixtures.json"), "w", encoding="utf-8") as f:
        json.dump(fixtures, f, indent=2)
    print("wrote", os.path.join(OUT_DIR, "fixtures.json"))


if __name__ == "__main__":
    main()
