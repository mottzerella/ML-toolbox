"""
Deep learning time-series forecasting tools (optional).

These handlers are intended to be invoked only when ENABLE_DEEP_LEARNING_TOOLS=1.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import os
import tempfile

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _require_enabled() -> None:
    if os.environ.get("ENABLE_DEEP_LEARNING_TOOLS") != "1":
        raise RuntimeError("Deep learning tools are disabled. Set ENABLE_DEEP_LEARNING_TOOLS=1 to enable.")


def _ensure_time_idx(df: pd.DataFrame, time_column: str) -> pd.DataFrame:
    if time_column not in df.columns:
        raise KeyError(f"Column not found: {time_column}")
    out = df.copy()
    t = out[time_column]
    if np.issubdtype(t.dtype, np.datetime64):
        dt = pd.to_datetime(t, errors="coerce")
        if dt.isna().all():
            raise ValueError("time_column could not be parsed as datetime")
        out["_time_idx"] = dt.view("int64") // 10**9
    else:
        out["_time_idx"] = pd.to_numeric(t, errors="coerce")
    out = out.dropna(subset=["_time_idx"])
    out["_time_idx"] = out["_time_idx"].astype(int)
    return out


def fit_temporal_fusion_transformer(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    _require_enabled()
    try:
        import lightning.pytorch as pl
        from lightning.pytorch.callbacks import EarlyStopping
        from pytorch_forecasting import TimeSeriesDataSet
        from pytorch_forecasting.metrics import QuantileLoss
        from pytorch_forecasting.models.temporal_fusion_transformer.tuning import optimize_hyperparameters  # noqa: F401
        from pytorch_forecasting.models.temporal_fusion_transformer import TemporalFusionTransformer
    except Exception as e:
        raise ImportError(
            "Deep learning dependencies missing. Install extras with: python -m pip install -e \".[deep_learning]\" "
            "and install torch appropriate for your platform."
        ) from e

    dataframe_name = str(params["dataframe_name"])
    target_column = str(params["target_column"])
    time_column = str(params["time_column"])
    group_columns = params.get("group_columns", [])
    known_cols = params.get("time_varying_known_columns", [])
    unknown_cols = params.get("time_varying_unknown_columns", [])
    static_cols = params.get("static_columns", [])
    max_encoder_length = int(params.get("max_encoder_length", 30))
    max_prediction_length = int(params.get("max_prediction_length", 7))
    hidden_size = int(params.get("hidden_size", 32))
    attention_head_size = int(params.get("attention_head_size", 4))
    dropout = float(params.get("dropout", 0.1))
    learning_rate = float(params.get("learning_rate", 0.001))
    max_epochs = int(params.get("max_epochs", 50))
    early_stopping_patience = int(params.get("early_stopping_patience", 5))
    quantiles = params.get("quantiles", [0.1, 0.5, 0.9])

    df = registry.get(dataframe_name)
    if target_column not in df.columns:
        raise KeyError(f"Column not found: {target_column}")

    data = _ensure_time_idx(df, time_column=time_column)
    data[target_column] = pd.to_numeric(data[target_column], errors="coerce")
    data = data.dropna(subset=[target_column])
    if len(data) < (max_encoder_length + max_prediction_length + 10):
        raise ValueError("not enough rows for requested encoder/prediction lengths")

    if not isinstance(group_columns, list):
        raise ValueError("group_columns must be an array")
    group_ids = [str(c) for c in group_columns] if group_columns else ["_series_id"]
    if "_series_id" in group_ids:
        data["_series_id"] = 0
    else:
        missing = [c for c in group_ids if c not in data.columns]
        if missing:
            raise KeyError(f"group_columns not found: {missing}")

    def _as_list(x) -> List[str]:
        return [str(c) for c in x] if isinstance(x, list) else []

    known = _as_list(known_cols)
    unknown = _as_list(unknown_cols)
    static = _as_list(static_cols)

    # Filter to columns present.
    for lst_name, lst in [("known", known), ("unknown", unknown), ("static", static)]:
        missing = [c for c in lst if c not in data.columns]
        if missing:
            raise KeyError(f"{lst_name} columns not found: {missing}")

    # Treat provided features as reals if numeric, otherwise categoricals.
    def _split_real_cat(cols: List[str]) -> (List[str], List[str]):
        reals: List[str] = []
        cats: List[str] = []
        for c in cols:
            if np.issubdtype(data[c].dtype, np.number):
                reals.append(c)
            else:
                cats.append(c)
        return reals, cats

    known_reals, known_cats = _split_real_cat(known)
    unknown_reals, unknown_cats = _split_real_cat(unknown)
    static_reals, static_cats = _split_real_cat(static)

    # Ensure time index ordering.
    data = data.sort_values(by=group_ids + ["_time_idx"])

    cutoff = data["_time_idx"].max() - max_prediction_length

    training = TimeSeriesDataSet(
        data[data["_time_idx"] <= cutoff],
        time_idx="_time_idx",
        target=target_column,
        group_ids=group_ids,
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        time_varying_known_reals=known_reals,
        time_varying_known_categoricals=known_cats,
        time_varying_unknown_reals=unknown_reals,
        time_varying_unknown_categoricals=unknown_cats,
        static_reals=static_reals,
        static_categoricals=static_cats,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(training, data[data["_time_idx"] > cutoff], stop_randomization=True)

    train_loader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)

    q_list = [float(q) for q in quantiles] if isinstance(quantiles, list) and len(quantiles) else [0.1, 0.5, 0.9]
    loss = QuantileLoss(quantiles=q_list)

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        loss=loss,
        log_interval=-1,
        log_val_interval=-1,
    )

    early_stop = EarlyStopping(monitor="val_loss", patience=early_stopping_patience, mode="min")
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        enable_checkpointing=True,
        logger=False,
        enable_model_summary=False,
        callbacks=[early_stop],
    )
    trainer.fit(model, train_loader, val_loader)

    # Predict quantiles.
    preds = model.predict(val_loader, mode="quantiles", quantiles=q_list)
    preds_np = preds.detach().cpu().numpy()
    # Aggregate across samples: use last prediction window and average over batch.
    # Shape: (n_samples, max_prediction_length, n_quantiles)
    q_idx = {q: i for i, q in enumerate(q_list)}
    median_q = 0.5 if 0.5 in q_idx else q_list[len(q_list) // 2]
    point = preds_np[:, :, q_idx[median_q]].mean(axis=0).tolist()
    lower = preds_np[:, :, q_idx[min(q_list)]].mean(axis=0).tolist()
    upper = preds_np[:, :, q_idx[max(q_list)]].mean(axis=0).tolist()
    quant_forecasts = {str(q): preds_np[:, :, q_idx[q]].mean(axis=0).tolist() for q in q_list}

    # Try to extract interpretation/attention; fall back to empty.
    encoder_imp: Dict[str, float] = {}
    decoder_imp: Dict[str, float] = {}
    static_imp: Dict[str, float] = {}
    attn: Dict[str, Any] = {}
    try:
        raw, x_in = model.predict(val_loader, mode="raw", return_x=True)
        interpretation = model.interpret_output(raw, reduction="sum")
        encoder_imp = {str(k): float(v) for k, v in interpretation.get("encoder_variables", {}).items()}
        decoder_imp = {str(k): float(v) for k, v in interpretation.get("decoder_variables", {}).items()}
        static_imp = {str(k): float(v) for k, v in interpretation.get("static_variables", {}).items()}
        attn = {"attention": interpretation.get("attention", None)}
    except Exception:
        pass

    ckpt_dir = tempfile.mkdtemp(prefix="ml_toolbox_tft_")
    model_path = os.path.join(ckpt_dir, "tft.ckpt")
    trainer.save_checkpoint(model_path)

    return {
        "predictions": {
            "point_forecast": [float(v) for v in point],
            "lower_bound": [float(v) for v in lower],
            "upper_bound": [float(v) for v in upper],
            "quantile_forecasts": quant_forecasts,
        },
        "feature_importance": {
            "encoder_importance": encoder_imp,
            "decoder_importance": decoder_imp,
            "static_importance": static_imp,
        },
        "attention_weights": attn,
        "training_metrics": {"train_loss": [], "val_loss": [], "best_epoch": int(getattr(trainer, "current_epoch", 0))},
        "model_path": model_path,
    }


def fit_nbeats(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    _require_enabled()
    try:
        import lightning.pytorch as pl
        from lightning.pytorch.callbacks import EarlyStopping
        from pytorch_forecasting import TimeSeriesDataSet
        from pytorch_forecasting.models.nbeats import NBeats
    except Exception as e:
        raise ImportError(
            "Deep learning dependencies missing. Install extras with: python -m pip install -e \".[deep_learning]\" "
            "and install torch appropriate for your platform."
        ) from e

    dataframe_name = str(params["dataframe_name"])
    target_column = str(params["target_column"])
    context_length = int(params.get("context_length", 30))
    prediction_length = int(params.get("prediction_length", 7))
    stack_types = params.get("stack_types", ["trend", "seasonality", "generic"])
    num_blocks = int(params.get("num_blocks", 3))
    num_layers = int(params.get("num_layers", 4))
    layer_size = int(params.get("layer_size", 256))
    max_epochs = int(params.get("max_epochs", 50))

    df = registry.get(dataframe_name)
    if target_column not in df.columns:
        raise KeyError(f"Column not found: {target_column}")

    data = df.copy()
    data["_time_idx"] = np.arange(len(data), dtype=int)
    data["_series_id"] = 0
    data[target_column] = pd.to_numeric(data[target_column], errors="coerce")
    data = data.dropna(subset=[target_column])
    if len(data) < (context_length + prediction_length + 10):
        raise ValueError("not enough rows for requested context/prediction lengths")

    cutoff = int(data["_time_idx"].max() - prediction_length)
    training = TimeSeriesDataSet(
        data[data["_time_idx"] <= cutoff],
        time_idx="_time_idx",
        target=target_column,
        group_ids=["_series_id"],
        max_encoder_length=context_length,
        max_prediction_length=prediction_length,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(training, data[data["_time_idx"] > cutoff], stop_randomization=True)

    train_loader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)

    model = NBeats.from_dataset(
        training,
        stack_types=[str(s) for s in stack_types] if isinstance(stack_types, list) else ["trend", "seasonality", "generic"],
        num_blocks=num_blocks,
        num_layers=num_layers,
        layer_widths=layer_size,
        learning_rate=1e-3,
        log_interval=-1,
        log_val_interval=-1,
    )

    early_stop = EarlyStopping(monitor="val_loss", patience=5, mode="min")
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        enable_checkpointing=True,
        logger=False,
        enable_model_summary=False,
        callbacks=[early_stop],
    )
    trainer.fit(model, train_loader, val_loader)

    preds = model.predict(val_loader)
    preds_np = preds.detach().cpu().numpy()
    point = preds_np.mean(axis=0).tolist()

    ckpt_dir = tempfile.mkdtemp(prefix="ml_toolbox_nbeats_")
    model_path = os.path.join(ckpt_dir, "nbeats.ckpt")
    trainer.save_checkpoint(model_path)

    return {
        "predictions": {"point_forecast": [float(v) for v in point], "confidence_intervals": {}},
        "decomposition": {"trend": [], "seasonality": [], "residual": []},
        "training_metrics": {"train_loss": [], "val_loss": []},
    }

