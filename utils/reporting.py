import torch

_EPS = 1e-8


def _to_tensor(x):
    try:
        return torch.from_numpy(x)
    except Exception:
        return x


def get_regr_metrics_pt(y_true, y_pred):
    # Keep the original API behavior but remove hard dependency on torchmetrics.
    y_pred = _to_tensor(y_pred)
    y_true = y_true

    y_pred = y_pred.float().view(-1)
    y_true = y_true.float().view(-1).to(y_pred.device)

    mae = torch.mean(torch.abs(y_pred - y_true))
    rmse = torch.sqrt(torch.mean((y_pred - y_true) ** 2))

    diff = (y_true - y_pred)
    ss_res = torch.sum(diff * diff)
    y_mean = torch.mean(y_true)
    ss_tot = torch.sum((y_true - y_mean) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + _EPS)

    smape = torch.mean(2.0 * torch.abs(y_pred - y_true) / (torch.abs(y_pred) + torch.abs(y_true) + _EPS))

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "SMAPE": smape}


def get_cls_metrics_binary_pt(y_true, y_pred):
    # Lazy import to avoid bringing torchmetrics (and torchvision) unless actually needed.
    import torchmetrics
    y_true = y_true.to(torch.long)

    mcc = torchmetrics.functional.classification.binary_matthews_corrcoef(y_pred, y_true, threshold=0.5)
    auroc = torchmetrics.functional.classification.binary_auroc(y_pred, y_true, thresholds=None)
    accuracy = torchmetrics.functional.classification.binary_accuracy(y_pred, y_true, threshold=0.5)
    f1 = torchmetrics.functional.classification.binary_f1_score(y_pred, y_true, threshold=0.5)

    return auroc, mcc, accuracy, f1


def get_cls_metrics_multilabel_pt(y_true, y_pred, num_cls):
    import torchmetrics
    y_true = y_true.to(torch.long)

    mcc = torchmetrics.functional.classification.multilabel_matthews_corrcoef(
        y_pred, y_true, num_labels=num_cls, threshold=0.5
    )
    auroc = torchmetrics.functional.classification.multilabel_auroc(
        y_pred, y_true, num_labels=num_cls, average="macro", thresholds=None
    )
    accuracy = torchmetrics.functional.classification.multilabel_accuracy(
        y_pred,
        y_true,
        num_labels=num_cls,
        average="macro",
        threshold=0.5,
    )
    f1 = torchmetrics.functional.classification.multilabel_f1_score(
        y_pred, y_true, num_labels=num_cls, average="macro", threshold=0.5
    )

    return auroc, mcc, accuracy, f1


def get_cls_metrics_multiclass_pt(y_true, y_pred, num_cls):
    import torchmetrics
    y_true = y_true.to(torch.long)

    if 0 not in set(y_true.tolist()):
        y_true = y_true - 1

    mcc = torchmetrics.functional.classification.multiclass_matthews_corrcoef(y_pred, y_true, num_classes=num_cls)
    auroc = torchmetrics.functional.classification.multiclass_auroc(
        y_pred, y_true, num_classes=num_cls, average="macro", thresholds=None
    )
    accuracy = torchmetrics.functional.classification.multiclass_accuracy(
        y_pred,
        y_true,
        num_classes=num_cls,
        average="macro",
    )
    f1 = torchmetrics.functional.classification.multiclass_f1_score(
        y_pred, y_true, num_classes=num_cls, average="macro"
    )
    ap = torchmetrics.functional.classification.multiclass_average_precision(
        y_pred,
        y_true,
        num_classes=num_cls,
        average="macro",
        thresholds=None
    )

    return auroc, mcc, accuracy, f1, ap
