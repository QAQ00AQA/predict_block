import os
import json


def save_arguments_to_json(argsdict, out_path):
    json_out_path = os.path.join(out_path, "hyperparameters.json")
    with open(json_out_path, "w", encoding="UTF-8") as f:
        json.dump(argsdict, f)
    return json_out_path


def load_arguments_from_json(json_path):
    with open(json_path, "r", encoding="UTF-8") as f:
        argsdict = json.load(f)

    return argsdict


def validate_argparse_arguments(argsdict):
    assert "seed" in argsdict
    assert "dataset_download_dir" in argsdict
    assert "lr" in argsdict
    assert "batch_size" in argsdict
    assert "norm_type" in argsdict
    assert "early_stopping_patience" in argsdict
    assert "graph_dim" in argsdict
    assert "xformers_or_torch_attn" in argsdict
    assert "hidden_dims" in argsdict
    assert "num_heads" in argsdict
    assert "sab_dropout" in argsdict
    assert "mab_dropout" in argsdict
    assert "pma_dropout" in argsdict
    assert "apply_attention_on" in argsdict
    assert "use_mlps" in argsdict
    assert "out_path" in argsdict


def get_wandb_name(argsdict):
    name = ""

    if argsdict["apply_attention_on"] == "node":
        name = "NSA"
    elif argsdict["apply_attention_on"] == "edge":
        name = "ESA"

    name += f"+{''.join(argsdict['layer_types'])}"

    if "dataset" not in argsdict:
        dataset = "QM9-TF"
    else:
        dataset = argsdict['dataset']

    name += f"+{argsdict['xformers_or_torch_attn']}+{dataset}+S={argsdict['seed']}"

    if "dataset_one_hot" not in argsdict:
        dataset_one_hot = "yes"
    else:
        dataset_one_hot = "no"
    name += f"+OH={dataset_one_hot}"

    name += f"+T={argsdict['dataset_target_name']}"
    name += f"+NRM={argsdict['norm_type']}"
    name += f"+PorP={argsdict['pre_or_post']}"
    name += f"+BS={argsdict['batch_size']}+LR={argsdict['lr']}"
    name += f"+GDIM={argsdict['graph_dim']}"

    name += f"+GC={argsdict['gradient_clip_val']}"
    name += f"+OPTD={argsdict['optimiser_weight_decay']}"

    if "pos_enc" in argsdict and argsdict["pos_enc"]:
        name += f"+PE={argsdict['pos_enc'].replace('+', '-')}"
    else:
        name += "+PE=None"

    name += f"+MLP={argsdict['use_mlps']}"
    name += f"+MLPT={argsdict['mlp_type']}"
    name += f"+MLPL={argsdict['mlp_layers']}"
    name += f"+MLPN={argsdict['mlp_hidden_size']}"
    name += f"+MLPLN={argsdict['use_mlp_ln']}"
    name += f"+MLPD={argsdict['mlp_dropout']}"

    name += f"+RL={argsdict['regression_loss_fn']}"

    if len(argsdict["hidden_dims"]) > 1 and len(set(argsdict["hidden_dims"])) == 1:
        dim = argsdict["hidden_dims"][0]
    else:
        dim = argsdict["hidden_dims"]

    if len(argsdict["num_heads"]) > 1 and len(set(argsdict["num_heads"])) == 1:
        heads = argsdict["num_heads"][0]
    else:
        heads = argsdict["num_heads"]

    name += f"+DIM={dim}+HEADS={heads}"
    name += f"+SDR={argsdict['sab_dropout']}+MSDR={argsdict['mab_dropout']}"
    name += f"+PDR={argsdict['pma_dropout']}"

    name += f"+RDR={argsdict['attn_residual_dropout']}"
    name += f"+PRDR={argsdict['pma_residual_dropout']}"

    if "transfer_learning_hq_or_lq" in argsdict:
        hq_or_lq = argsdict["transfer_learning_hq_or_lq"]
        ind_or_trans = argsdict['transfer_learning_inductive_or_transductive']
        retrain_lq_to_hq = argsdict['transfer_learning_retrain_lq_to_hq'] == "yes"

        name += f"+TF-HQorLQ={hq_or_lq}"
        name += f"+TF-IorT={ind_or_trans}"
        name += f"+TF-tune={retrain_lq_to_hq}"

    return name


# ----------------------
# 通用配置文件读写（YAML/JSON）与映射到 argparse 默认值
# Config 优先级：脚本内置默认 < 配置文件 < 命令行参数
# ----------------------

def load_config_file(config_path: str):
    """读取 YAML/JSON 配置文件并返回 dict。
    - 支持 .yaml/.yml/.json
    - 失败时抛出异常
    """
    ext = os.path.splitext(config_path)[1].lower()
    if ext in [".yaml", ".yml"]:
        try:
            import yaml  # type: ignore
        except Exception as e:
            raise ImportError("需要安装 PyYAML 才能读取 YAML 配置: pip install pyyaml") from e
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg or {}
    elif ext == ".json":
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {ext}")


def _set_if_not_none(d: dict, key: str, value):
    if value is not None:
        d[key] = value


def config_to_baseline_defaults(cfg: dict) -> dict:
    """把统一配置（dataset/model/training/...）映射成 baseline 脚本 argparse 的默认值。
    仅对配置中显式给出的项进行覆盖（避免把 None 覆盖到已有默认）。
    """
    out = {}
    dataset = cfg.get("dataset", {}) or {}
    model = cfg.get("model", {}) or {}
    training = cfg.get("training", {}) or {}

    # dataset
    _set_if_not_none(out, "dataset", dataset.get("name"))
    _set_if_not_none(out, "dataset_download_dir", dataset.get("root"))
    _set_if_not_none(out, "target_name", dataset.get("target"))
    _set_if_not_none(out, "one_hot", dataset.get("one_hot"))
    _set_if_not_none(out, "pe_types", dataset.get("pe_types"))

    # training
    _set_if_not_none(out, "seed", training.get("seed"))
    _set_if_not_none(out, "out_path", training.get("out_path"))
    _set_if_not_none(out, "lr", training.get("lr"))
    _set_if_not_none(out, "batch_size", training.get("batch_size"))
    # 注意：脚本里 Estimator 参数叫 optimiser_weight_decay，但 argparse 参数叫 weight_decay
    _set_if_not_none(out, "optimiser_weight_decay", training.get("weight_decay"))
    _set_if_not_none(out, "weight_decay", training.get("weight_decay"))
    _set_if_not_none(out, "max_epochs", training.get("max_epochs"))
    _set_if_not_none(out, "early_stopping_patience", training.get("patience"))
    _set_if_not_none(out, "patience", training.get("patience"))

    _set_if_not_none(out, "gradient_clip_val", training.get("grad_clip"))
    _set_if_not_none(out, "precision", training.get("precision"))
    _set_if_not_none(out, "monitor", training.get("monitor"))
    _set_if_not_none(out, "regression_loss_fn", training.get("regression_loss"))

    # model
    _set_if_not_none(out, "graph_dim", model.get("graph_dim"))
    _set_if_not_none(out, "apply_attention_on", model.get("apply_attention_on"))
    _set_if_not_none(out, "layer_types", model.get("layer_types"))
    _set_if_not_none(out, "hidden_dims", model.get("hidden_dims"))
    _set_if_not_none(out, "num_heads", model.get("num_heads"))
    _set_if_not_none(out, "mlp_hidden_size", model.get("mlp_hidden_size"))
    _set_if_not_none(out, "mlp_type", model.get("mlp_type"))
    _set_if_not_none(out, "mlp_layers", model.get("mlp_layers"))
    _set_if_not_none(out, "mlp_dropout", model.get("mlp_dropout"))
    _set_if_not_none(out, "use_mlps", model.get("use_mlps"))
    _set_if_not_none(out, "norm_type", model.get("norm_type"))
    _set_if_not_none(out, "pre_or_post", model.get("pre_or_post"))
    _set_if_not_none(out, "xformers_or_torch_attn", model.get("xformers_or_torch_attn"))
    _set_if_not_none(out, "sab_dropout", model.get("sab_dropout"))
    _set_if_not_none(out, "mab_dropout", model.get("mab_dropout"))
    _set_if_not_none(out, "pma_dropout", model.get("pma_dropout"))
    _set_if_not_none(out, "attn_residual_dropout", model.get("attn_residual_dropout"))
    _set_if_not_none(out, "pma_residual_dropout", model.get("pma_residual_dropout"))

    return out


def config_to_moe_defaults(cfg: dict) -> dict:
    """把统一配置映射成 MoE 脚本 argparse 的默认值（含 MoE 专属段）。"""
    out = config_to_baseline_defaults(cfg)
    moe = cfg.get("moe", {}) or {}

    _set_if_not_none(out, "baseline_ckpt", moe.get("baseline_ckpt"))
    _set_if_not_none(out, "baseline_config_json", moe.get("baseline_config_json"))
    _set_if_not_none(out, "moe_num_experts", moe.get("num_experts"))
    _set_if_not_none(out, "moe_top_k", moe.get("top_k"))
    _set_if_not_none(out, "moe_aux_weight", moe.get("aux_weight"))
    _set_if_not_none(out, "freeze_attention", moe.get("freeze_attention"))
    _set_if_not_none(out, "train_output_head", moe.get("train_output_head"))

    return out
