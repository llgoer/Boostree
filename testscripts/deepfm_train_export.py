"""Standalone DeepFM training / ONNX export / verification test script.

Self-contained: no project configuration, data sources, or external services.
It builds a DeepFM model with the same structure used by Boostree's DeepFM
ONNX tests, trains it on synthetic data, exports ONNX (two-input and
single-input layouts), and verifies outputs against ONNX Runtime.

ONNX conventions:
- two-input:  x_cat int64 [N, F] + x_num float32 [N, D] -> prob float32 [N, 1]
- single-input: input_features float32 [N, F + D]      -> prob float32 [N, 1]
- opset 17, dynamic batch, eval mode (BatchNorm uses running stats, Dropout is identity).

Usage:
    python testscripts/deepfm_train_export.py
    python testscripts/deepfm_train_export.py --export-dir /tmp/out --samples 512 --epochs 3
"""

import argparse
import inspect
import json
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

warnings.filterwarnings("ignore")


# ======================== Model ========================
class FactorizationMachine(nn.Module):
    def forward(self, x):
        square_of_sum = torch.sum(x, dim=1) ** 2
        sum_of_square = torch.sum(x ** 2, dim=1)
        return 0.5 * torch.sum(square_of_sum - sum_of_square, dim=1, keepdim=True)


class MultiLayerPerceptron(nn.Module):
    def __init__(self, input_dim, hidden_units, dropout=0.3, use_bn=True):
        super().__init__()
        layers = []
        in_dim = input_dim
        for hidden in hidden_units:
            layers.append(nn.Linear(in_dim, hidden))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden
        self.mlp = nn.Sequential(*layers)
        self.output_dim = hidden_units[-1] if hidden_units else input_dim

    def forward(self, x):
        return self.mlp(x)


class NumericPreprocessor(nn.Module):
    """Numeric preprocessing baked into the model / ONNX graph.

    - base numerics: standardize + clip to [-10, 10]
    - extra numerics: (PCA projection) + standardize + clip to [-10, 10]
    """

    def __init__(
        self,
        base_dim,
        app_raw_dim=0,
        app_pca_dim=0,
        base_mean=None,
        base_scale=None,
        app_mean=None,
        app_components_t=None,
        app_out_mean=None,
        app_out_scale=None,
    ):
        super().__init__()
        self.base_dim = int(base_dim)
        self.app_raw_dim = int(app_raw_dim)
        self.app_pca_dim = int(app_pca_dim) if self.app_raw_dim > 0 else 0
        self.out_dim = self.base_dim + self.app_pca_dim

        if self.base_dim > 0:
            bm = torch.zeros(self.base_dim) if base_mean is None else torch.as_tensor(base_mean, dtype=torch.float32)
            bs = torch.ones(self.base_dim) if base_scale is None else torch.as_tensor(base_scale, dtype=torch.float32)
            self.register_buffer("base_mean", bm)
            self.register_buffer("base_scale", bs)

        if self.app_raw_dim > 0 and self.app_pca_dim > 0:
            am = torch.zeros(self.app_raw_dim) if app_mean is None else torch.as_tensor(app_mean, dtype=torch.float32)
            if app_components_t is None:
                ct = torch.zeros((self.app_raw_dim, self.app_pca_dim))
            else:
                ct = torch.as_tensor(app_components_t, dtype=torch.float32)
            om = torch.zeros(self.app_pca_dim) if app_out_mean is None else torch.as_tensor(app_out_mean, dtype=torch.float32)
            os_ = torch.ones(self.app_pca_dim) if app_out_scale is None else torch.as_tensor(app_out_scale, dtype=torch.float32)
            self.register_buffer("app_mean", am)
            self.register_buffer("app_components_t", ct)
            self.register_buffer("app_out_mean", om)
            self.register_buffer("app_out_scale", os_)

    def forward(self, x_num):
        parts = []
        if self.base_dim > 0:
            base = x_num[:, : self.base_dim]
            base = (base - self.base_mean) / self.base_scale
            parts.append(torch.clamp(base, -10.0, 10.0))
        if self.app_raw_dim > 0 and self.app_pca_dim > 0:
            off = self.base_dim
            app = x_num[:, off : off + self.app_raw_dim]
            z = torch.matmul(app - self.app_mean, self.app_components_t)
            z = (z - self.app_out_mean) / self.app_out_scale
            parts.append(torch.clamp(z, -10.0, 10.0))
        if not parts:
            return x_num[:, :0]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class DeepFM(nn.Module):
    """DeepFM = first-order linear + FM second-order + DNN -> logits.

    - x_cat: int64 [B, F], raw codes (-1 denotes unknown)
    - x_num: float32 [B, D], raw numeric features (standardized/PCA in-model)
    - forward() returns logits for training (BCEWithLogitsLoss)
    - predict_proba() returns probabilities including the prior logit shift
    """

    def __init__(
        self,
        categorical_field_dims,
        numeric_dim,
        embed_dim=16,
        dnn_hidden_units=(256, 128, 64),
        dnn_dropout=0.3,
        use_bn=True,
        base_numeric_dim=None,
        app_raw_dim=0,
        app_pca_dim=0,
        base_mean=None,
        base_scale=None,
        app_mean=None,
        app_components_t=None,
        app_out_mean=None,
        app_out_scale=None,
    ):
        super().__init__()
        if not categorical_field_dims:
            raise ValueError("DeepFM requires at least one categorical feature")

        self.categorical_field_dims = [int(d) for d in categorical_field_dims]
        self.num_fields = len(self.categorical_field_dims)
        self.numeric_dim = int(numeric_dim)
        self.embed_dim = int(embed_dim)
        if isinstance(dnn_hidden_units, str):
            dnn_hidden_units = [int(x) for x in dnn_hidden_units.split(",") if str(x).strip()]
        self.dnn_hidden_units = [int(h) for h in dnn_hidden_units]
        self.dnn_dropout = float(dnn_dropout)
        self.use_bn = bool(use_bn)

        self.base_numeric_dim = (
            self.numeric_dim - int(app_raw_dim) if base_numeric_dim is None else int(base_numeric_dim)
        )
        self.app_raw_dim = int(app_raw_dim)
        self.app_pca_dim = int(app_pca_dim) if self.app_raw_dim > 0 else 0

        field_dims = self.categorical_field_dims
        total_vocab = int(sum(field_dims))
        offsets = [0] + list(np.cumsum(field_dims)[:-1])
        self._max_code_value = int(max(field_dims) - 2)
        self.register_buffer("field_dims", torch.tensor(field_dims, dtype=torch.long))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.register_buffer("max_code", torch.tensor(self._max_code_value, dtype=torch.long))
        self.register_buffer("prior_logit_shift", torch.zeros(1, dtype=torch.float32))

        self.embedding = nn.Embedding(total_vocab, self.embed_dim)
        self.linear = nn.Embedding(total_vocab, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        self.fm = FactorizationMachine()

        self.numeric_transform = NumericPreprocessor(
            self.base_numeric_dim,
            app_raw_dim=self.app_raw_dim,
            app_pca_dim=self.app_pca_dim,
            base_mean=base_mean,
            base_scale=base_scale,
            app_mean=app_mean,
            app_components_t=app_components_t,
            app_out_mean=app_out_mean,
            app_out_scale=app_out_scale,
        )
        self.transformed_numeric_dim = self.numeric_transform.out_dim

        self.numeric_linear = (
            nn.Linear(self.transformed_numeric_dim, 1, bias=False)
            if self.transformed_numeric_dim > 0
            else None
        )

        dnn_input_dim = self.num_fields * self.embed_dim + self.transformed_numeric_dim
        self.dnn = MultiLayerPerceptron(
            dnn_input_dim, self.dnn_hidden_units, self.dnn_dropout, self.use_bn
        )
        self.final = nn.Linear(self.dnn.output_dim, 1)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)

    def set_prior_logit_shift(self, shift):
        with torch.no_grad():
            self.prior_logit_shift.fill_(float(shift))

    def _compute_logits(self, x_cat, x_num):
        # unknown(-1) -> 0; code c -> c + 1; clamp guards against out-of-range codes
        ids = torch.clamp(x_cat, min=-1, max=self._max_code_value) + 1
        flat_ids = ids + self.offsets.unsqueeze(0)

        embed = self.embedding(flat_ids)                     # [B, F, E]
        linear_out = self.linear(flat_ids).sum(dim=1) + self.bias
        fm_out = self.fm(embed)

        embed_flat = embed.reshape(embed.size(0), -1)
        if self.transformed_numeric_dim > 0:
            num = self.numeric_transform(x_num)
            linear_out = linear_out + self.numeric_linear(num)
            dnn_in = torch.cat([embed_flat, num], dim=1)
        else:
            dnn_in = embed_flat

        dnn_out = self.final(self.dnn(dnn_in))
        return linear_out + fm_out + dnn_out

    def forward(self, x_cat, x_num):
        # training uses logits without the prior shift
        return self._compute_logits(x_cat, x_num)

    def predict_logits(self, x_cat, x_num):
        return self._compute_logits(x_cat, x_num) + self.prior_logit_shift

    def predict_proba(self, x_cat, x_num):
        return torch.sigmoid(self.predict_logits(x_cat, x_num))

    def get_config(self):
        return {
            "categorical_field_dims": self.categorical_field_dims,
            "numeric_dim": self.numeric_dim,
            "base_numeric_dim": self.base_numeric_dim,
            "app_raw_dim": self.app_raw_dim,
            "app_pca_dim": self.app_pca_dim,
            "embed_dim": self.embed_dim,
            "dnn_hidden_units": self.dnn_hidden_units,
            "dnn_dropout": self.dnn_dropout,
            "use_bn": self.use_bn,
        }


class DeepFMProbabilityWrapper(nn.Module):
    """Two-input ONNX export wrapper returning probabilities."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_cat, x_num):
        return self.model.predict_proba(x_cat, x_num)


class DeepFMSingleInputWrapper(nn.Module):
    """Single-input ONNX export wrapper: float32 [B, F + D] -> Slice + Cast(long)."""

    def __init__(self, model, n_fields):
        super().__init__()
        self.model = model
        self.n_fields = int(n_fields)

    def forward(self, input_features):
        x_cat = input_features[:, : self.n_fields].to(torch.long)
        x_num = input_features[:, self.n_fields :]
        return self.model.predict_proba(x_cat, x_num)


# ======================== Dataset / Trainer ========================
class CVRDataset(Dataset):
    def __init__(self, cat_arr, num_arr, y_arr):
        self.cat = torch.from_numpy(np.ascontiguousarray(cat_arr, dtype=np.int64))
        self.num = torch.from_numpy(np.ascontiguousarray(num_arr, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y_arr, dtype=np.float32)).reshape(-1, 1)

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.cat[idx], self.num[idx], self.y[idx]


class DeepFMTrainer:
    def __init__(self, model, device=None):
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)

    def train(self, train_loader, val_loader, params):
        pos_weight = params.get("pos_weight") or None
        if pos_weight is not None and pos_weight <= 0:
            pos_weight = None
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([float(pos_weight)], device=self.device) if pos_weight else None
        )
        optimizer = AdamW(
            self.model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params["weight_decay"],
        )

        epochs = int(params["epochs"])
        steps_per_epoch = max(1, len(train_loader))
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = max(1, int(params.get("warmup_epochs", 0) * steps_per_epoch))

        def lr_lambda(step):
            if step < warmup_steps:
                return max(1e-8, float(step) / warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda)
        best_auc = -1.0
        best_state = None
        patience_counter = 0
        min_delta = float(params.get("min_delta", 0.0005))

        for epoch in range(epochs):
            self.model.train()
            total_loss, steps = 0.0, 0
            for batch_cat, batch_num, batch_y in train_loader:
                if self.model.use_bn and batch_cat.size(0) < 2:
                    # BatchNorm1d in training mode requires batch > 1
                    continue
                batch_cat = batch_cat.to(self.device)
                batch_num = batch_num.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_cat, batch_num)
                loss = criterion(logits, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()

                total_loss += float(loss.item())
                steps += 1

            val_metrics = self.evaluate(val_loader)
            print(
                f"epoch {epoch + 1:2d} | loss={total_loss / max(steps, 1):.4f} | "
                f"val_auc={_fmt_metric(val_metrics['auc'])} | "
                f"val_logloss={_fmt_metric(val_metrics['logloss'])}"
            )

            val_auc = val_metrics["auc"] if val_metrics["auc"] is not None else -1.0
            if best_state is None or val_auc > best_auc + min_delta:
                best_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= int(params.get("patience", 8)):
                print(f"early stopping at epoch {epoch + 1}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return best_auc

    def predict_proba(self, data_loader):
        self.model.eval()
        preds = []
        with torch.no_grad():
            for batch_cat, batch_num, _ in data_loader:
                p = self.model.predict_proba(batch_cat.to(self.device), batch_num.to(self.device))
                preds.append(p.detach().cpu().numpy().reshape(-1))
        if not preds:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(preds).astype(np.float64)

    def evaluate(self, data_loader):
        probs = self.predict_proba(data_loader)
        y_true = data_loader.dataset.y.numpy().reshape(-1)
        return compute_metrics(y_true, probs)


def _fmt_metric(value):
    return "N/A" if value is None else f"{value:.4f}"


# ======================== Preprocessing / Metrics / Calibration ========================
def fit_numeric_preprocessor(base_X, app_X=None, app_pca_dim=0):
    """Fit numeric standardization and optional PCA parameters on training data."""
    base_dim = int(base_X.shape[1]) if base_X is not None else 0
    app_raw_dim = int(app_X.shape[1]) if app_X is not None else 0

    if base_dim > 0:
        base_clean = np.nan_to_num(np.asarray(base_X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        base_mean = np.nanmean(base_clean, axis=0)
        base_std = np.nanstd(base_clean, axis=0)
        base_mean = np.nan_to_num(base_mean, nan=0.0).astype(np.float32)
        base_std = np.nan_to_num(base_std, nan=1.0).astype(np.float32)
        base_std = np.where(base_std < 1e-6, 1.0, base_std).astype(np.float32)
    else:
        base_mean = np.zeros(0, dtype=np.float32)
        base_std = np.ones(0, dtype=np.float32)

    result = {
        "base_dim": base_dim,
        "base_mean": base_mean,
        "base_scale": base_std,
        "app_raw_dim": app_raw_dim,
        "app_pca_dim": 0,
        "app_mean": None,
        "app_components_t": None,
        "app_out_mean": None,
        "app_out_scale": None,
        "app_explained_variance": None,
    }

    if app_raw_dim > 0:
        app_clean = np.nan_to_num(np.asarray(app_X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        requested = int(app_pca_dim) if app_pca_dim and app_pca_dim > 0 else min(32, app_raw_dim)
        n_comp = max(1, min(requested, app_raw_dim, app_clean.shape[0]))
        pca = PCA(n_components=n_comp, random_state=42)
        projected = pca.fit_transform(app_clean).astype(np.float32)
        out_mean = projected.mean(axis=0).astype(np.float32)
        out_std = projected.std(axis=0).astype(np.float32)
        out_std = np.where(out_std < 1e-6, 1.0, out_std).astype(np.float32)
        result.update({
            "app_pca_dim": n_comp,
            "app_mean": pca.mean_.astype(np.float32),
            "app_components_t": pca.components_.astype(np.float32).T.copy(),
            "app_out_mean": out_mean,
            "app_out_scale": out_std,
            "app_explained_variance": float(pca.explained_variance_ratio_.sum()),
        })

    return result


def compute_metrics(y_true, probs):
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-15, 1.0 - 1e-15)
    metrics = {
        "n": int(len(y)),
        "true_rate": float(y.mean()) if len(y) else 0.0,
        "pred_mean": float(p.mean()) if len(p) else 0.0,
    }
    try:
        metrics["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None
    except Exception:
        metrics["auc"] = None
    try:
        metrics["logloss"] = float(log_loss(y, p, labels=[0, 1]))
    except Exception:
        metrics["logloss"] = None
    try:
        metrics["accuracy"] = float(accuracy_score(y, (p >= 0.5).astype(int)))
    except Exception:
        metrics["accuracy"] = None
    return metrics


def fit_platt(probs, y_true):
    """Fit Platt scaling in logit space: z = a * logit(p) + b."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-15, 1.0 - 1e-15)
    y = np.asarray(y_true).reshape(-1).astype(int)
    if len(np.unique(y)) < 2:
        return None
    z = np.clip(np.log(p / (1.0 - p)), -50.0, 50.0).reshape(-1, 1)
    lr = LogisticRegression()
    lr.fit(z, y)
    return {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0]), "n": int(len(y))}


def apply_platt(probs, platt):
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-15, 1.0 - 1e-15)
    z = np.clip(np.log(p / (1.0 - p)), -50.0, 50.0)
    z = platt["a"] * z + platt["b"]
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ======================== ONNX Export / Verification ========================
def _torch_onnx_export(wrapper, args_tuple, path, input_names, dynamic_axes, opset):
    kwargs = {
        "export_params": True,
        "opset_version": int(opset),
        "do_constant_folding": True,
        "input_names": list(input_names),
        "output_names": ["prob"],
        "dynamic_axes": dynamic_axes,
    }
    # Use the legacy TorchScript exporter so the graph stays within Boostree's
    # supported operator subset.
    try:
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kwargs["dynamo"] = False
    except Exception:
        pass
    try:
        if "training" in inspect.signature(torch.onnx.export).parameters:
            kwargs["training"] = torch.onnx.TrainingMode.EVAL
    except Exception:
        pass
    torch.onnx.export(wrapper, args_tuple, path, **kwargs)


def verify_onnx_model(path, layout, model, sample_cat, sample_num):
    result = {}
    try:
        import onnx
        onnx.checker.check_model(path)
        result["checker"] = "ok"
    except Exception as exc:
        result["checker"] = f"failed/unavailable: {exc}"

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        input_names = [i.name for i in sess.get_inputs()]
        if layout == "two":
            feeds = {
                "x_cat": np.asarray(sample_cat, dtype=np.int64),
                "x_num": np.asarray(sample_num, dtype=np.float32),
            }
        else:
            feeds = {
                input_names[0]: np.concatenate(
                    [np.asarray(sample_cat, dtype=np.float32), np.asarray(sample_num, dtype=np.float32)],
                    axis=1,
                )
            }
        ort_out = np.asarray(sess.run(None, feeds)[0]).reshape(-1)
        with torch.no_grad():
            torch_out = model.predict_proba(
                torch.from_numpy(np.asarray(sample_cat, dtype=np.int64)),
                torch.from_numpy(np.asarray(sample_num, dtype=np.float32)),
            ).numpy().reshape(-1)
        max_diff = float(np.max(np.abs(ort_out - torch_out))) if len(ort_out) else 0.0
        result["max_abs_diff"] = max_diff
        result["ok"] = bool(max_diff <= 1e-4)
        print(f"ONNX verify [{os.path.basename(path)}] max_abs_diff={max_diff:.6g}")
    except Exception as exc:
        result["runtime"] = f"failed/unavailable: {exc}"
        print(f"[WARN] ONNX Runtime verify skipped/failed: {exc}")
    return result


def export_onnx_models(
    model,
    out_dir,
    model_name="deepfm",
    n_fields=None,
    numeric_dim=None,
    sample_cat=None,
    sample_num=None,
    opset=17,
    layout="both",
):
    """Export a DeepFM model to ONNX (two-input and/or single-input layout)."""
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    if n_fields is None:
        n_fields = model.num_fields
    if numeric_dim is None:
        numeric_dim = model.numeric_dim
    if sample_cat is None:
        sample_cat = np.zeros((1, n_fields), dtype=np.int64)
    if sample_num is None:
        sample_num = np.zeros((1, numeric_dim), dtype=np.float32)
    sample_cat = np.asarray(sample_cat, dtype=np.int64)
    sample_num = np.asarray(sample_num, dtype=np.float32)

    info = {}
    if layout in ("two", "both"):
        path_two = os.path.join(out_dir, f"{model_name}.onnx")
        wrapper = DeepFMProbabilityWrapper(model).eval()
        dummy_cat = torch.zeros((1, max(n_fields, 1)), dtype=torch.long)
        dummy_num = torch.zeros((1, max(numeric_dim, 0)), dtype=torch.float32)
        _torch_onnx_export(
            wrapper,
            (dummy_cat, dummy_num),
            path_two,
            input_names=["x_cat", "x_num"],
            dynamic_axes={"x_cat": {0: "batch"}, "x_num": {0: "batch"}, "prob": {0: "batch"}},
            opset=opset,
        )
        info["two_input"] = {
            "file": os.path.basename(path_two),
            "layout": "two",
            "input_names": ["x_cat", "x_num"],
            "input_dtypes": {"x_cat": "int64", "x_num": "float32"},
            "output_names": ["prob"],
            "output_shape": ["batch", 1],
            "opset": int(opset),
            "verification": verify_onnx_model(path_two, "two", model, sample_cat, sample_num),
        }

    if layout in ("single", "both"):
        path_single = os.path.join(out_dir, f"{model_name}_single.onnx")
        wrapper = DeepFMSingleInputWrapper(model, n_fields).eval()
        dummy = torch.zeros((1, max(n_fields + numeric_dim, 1)), dtype=torch.float32)
        _torch_onnx_export(
            wrapper,
            (dummy,),
            path_single,
            input_names=["input_features"],
            dynamic_axes={"input_features": {0: "batch"}, "prob": {0: "batch"}},
            opset=opset,
        )
        info["single_input"] = {
            "file": os.path.basename(path_single),
            "layout": "single",
            "input_names": ["input_features"],
            "input_dtypes": {"input_features": "float32"},
            "output_names": ["prob"],
            "output_shape": ["batch", 1],
            "opset": int(opset),
            "verification": verify_onnx_model(path_single, "single", model, sample_cat, sample_num),
        }

    return info


# ======================== Synthetic Data / Self-test ========================
def make_synthetic_data(
    n_samples=512,
    field_dims=(4, 6, 10),
    base_numeric_dim=3,
    app_raw_dim=5,
    seed=42,
):
    """Generate deterministic synthetic categorical/numeric features and labels."""
    rng = np.random.RandomState(seed)
    field_dims = [int(d) for d in field_dims]
    cat = np.zeros((n_samples, len(field_dims)), dtype=np.int64)
    for i, d in enumerate(field_dims):
        # codes in [-1, d - 2]; -1 denotes unknown
        cat[:, i] = rng.randint(-1, max(d - 1, 1), size=n_samples)
    num = rng.randn(n_samples, base_numeric_dim + app_raw_dim).astype(np.float32)

    logits = np.zeros(n_samples, dtype=np.float64)
    for i, d in enumerate(field_dims):
        w = rng.randn(d + 1) * 0.6
        logits += w[np.clip(cat[:, i], min=-1, max=d - 2) + 1]
    if base_numeric_dim + app_raw_dim > 0:
        logits += num @ rng.randn(num.shape[1]) * 0.5
    logits += rng.randn(n_samples) * 0.3
    y = (rng.uniform(size=n_samples) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    if y.min() == y.max():
        y[0] = 1.0 - y[0]
    return cat, num, y


def build_model_from_numeric_fit(cat, num, field_dims, base_numeric_dim, app_raw_dim,
                                 embed_dim=8, hidden=(16, 8), use_bn=True,
                                 app_pca_dim=0, prior_shift=0.0):
    """Fit the numeric preprocessor and construct a matching DeepFM model."""
    base_X = num[:, :base_numeric_dim] if base_numeric_dim > 0 else None
    app_X = num[:, base_numeric_dim:] if app_raw_dim > 0 else None
    num_cfg = fit_numeric_preprocessor(base_X, app_X, app_pca_dim=app_pca_dim)
    model = DeepFM(
        categorical_field_dims=field_dims,
        numeric_dim=base_numeric_dim + app_raw_dim,
        embed_dim=embed_dim,
        dnn_hidden_units=list(hidden),
        dnn_dropout=0.1,
        use_bn=use_bn,
        base_numeric_dim=base_numeric_dim,
        app_raw_dim=app_raw_dim,
        app_pca_dim=num_cfg["app_pca_dim"],
        base_mean=num_cfg["base_mean"],
        base_scale=num_cfg["base_scale"],
        app_mean=num_cfg["app_mean"],
        app_components_t=num_cfg["app_components_t"],
        app_out_mean=num_cfg["app_out_mean"],
        app_out_scale=num_cfg["app_out_scale"],
    )
    if prior_shift:
        model.set_prior_logit_shift(prior_shift)
    return model, num_cfg


def self_test(args):
    cat, num, y = make_synthetic_data(
        n_samples=args.samples,
        field_dims=[int(x) for x in args.field_dims.split(",")],
        base_numeric_dim=args.base_numeric_dim,
        app_raw_dim=args.app_raw_dim,
        seed=args.seed,
    )
    n = len(y)
    n_train = max(1, int(n * 0.8))
    train_ds = CVRDataset(cat[:n_train], num[:n_train], y[:n_train])
    val_ds = CVRDataset(cat[n_train:], num[n_train:], y[n_train:])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    model, _ = build_model_from_numeric_fit(
        cat, num,
        field_dims=[int(x) for x in args.field_dims.split(",")],
        base_numeric_dim=args.base_numeric_dim,
        app_raw_dim=args.app_raw_dim,
        embed_dim=args.embed_dim,
        hidden=hidden,
        use_bn=args.use_bn,
        app_pca_dim=args.app_pca_dim,
        prior_shift=args.prior_shift,
    )

    trainer = DeepFMTrainer(model)
    trainer.train(train_loader, val_loader, {
        "learning_rate": args.learning_rate,
        "weight_decay": 1e-4,
        "epochs": args.epochs,
        "patience": args.patience,
        "warmup_epochs": 1,
    })
    metrics = trainer.evaluate(val_loader)
    print("metrics:", json.dumps({k: v for k, v in metrics.items() if k != "quantiles"}))

    # Platt calibration sanity check.
    val_probs = trainer.predict_proba(val_loader)
    platt = fit_platt(val_probs, (val_ds.y.numpy().reshape(-1) >= 0.5).astype(int))
    if platt is not None:
        cal = apply_platt(val_probs, platt)
        print(f"platt: a={platt['a']:.6f} b={platt['b']:.6f} n={platt['n']} mean={float(cal.mean()):.6f}")

    info = export_onnx_models(
        model,
        args.export_dir,
        model_name=args.model_name,
        n_fields=len(cat[0]),
        numeric_dim=num.shape[1],
        sample_cat=cat[:3],
        sample_num=num[:3],
        opset=args.onnx_opset,
        layout=args.onnx_layout,
    )
    with open(os.path.join(args.export_dir, f"{args.model_name}_info.json"), "w", encoding="utf-8") as f:
        json.dump({"config": model.get_config(), "onnx": info}, f, indent=2)

    ok = True
    for layout in ("two_input", "single_input"):
        if layout in info and not info[layout].get("verification", {}).get("ok", False):
            ok = False
    if not ok:
        raise SystemExit("ONNX verification failed")
    print(f"exported to {os.path.abspath(args.export_dir)}")
    print("SELFTEST PASSED")


def build_parser():
    p = argparse.ArgumentParser(description="Standalone DeepFM train/export/verify test script")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--field-dims", default="4,6,10")
    p.add_argument("--base-numeric-dim", type=int, default=3)
    p.add_argument("--app-raw-dim", type=int, default=5)
    p.add_argument("--app-pca-dim", type=int, default=2)
    p.add_argument("--embed-dim", type=int, default=8)
    p.add_argument("--hidden", default="16,8")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--use-bn", dest="use_bn", action="store_true", default=True)
    p.add_argument("--no-use-bn", dest="use_bn", action="store_false")
    p.add_argument("--prior-shift", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-name", default="deepfm")
    p.add_argument("--export-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    p.add_argument("--onnx-opset", type=int, default=17)
    p.add_argument("--onnx-layout", choices=["two", "single", "both"], default="both")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    self_test(args)


if __name__ == "__main__":
    main()
