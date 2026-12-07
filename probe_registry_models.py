"""Describe what spfm.mlflow.load_model returns for each model of models_registry.csv.

Run where spfm and the MLflow registry are available (e.g. the spfm.sif container):

    python probe_registry_models.py [registry_name ...] > probe_registry_models.txt 2>&1

For each model it prints: the returned type, its attributes of interest
(patch size, embed dim, image size, channels, registers), the top-level
children, the forward signature, and the output of a forward pass on a
dummy 224 x 224 input (also 3 and 1 channel), plus forward_features /
get_intermediate_layers when available.
"""

import inspect
import sys
import traceback

import pandas as pd
import torch

import spfm

ATTRS = (
    "patch_size", "embed_dim", "num_features", "hidden_size", "img_size", "image_size",
    "in_chans", "num_channels", "in_channels", "num_register_tokens", "n_storage_tokens",
    "num_prefix_tokens", "cls_token", "register_tokens", "config", "default_cfg",
)


def describe(obj, depth=0):
    pad = "  " * depth
    if torch.is_tensor(obj):
        return f"{pad}Tensor{tuple(obj.shape)} {obj.dtype}"
    if isinstance(obj, dict):
        return "\n".join([f"{pad}dict:"] + [f"{pad}  [{k!r}]\n{describe(v, depth + 2)}" for k, v in obj.items()])
    if isinstance(obj, (list, tuple)):
        return "\n".join([f"{pad}{type(obj).__name__}[{len(obj)}]:"] + [describe(v, depth + 1) for v in obj[:6]])
    if hasattr(obj, "__dict__") and hasattr(obj, "keys"):  # ModelOutput
        return "\n".join([f"{pad}{type(obj).__name__}:"] + [f"{pad}  .{k}\n{describe(obj[k], depth + 2)}" for k in obj.keys()])
    return f"{pad}{type(obj).__name__}: {str(obj)[:200]}"


def try_call(name, fn):
    try:
        with torch.no_grad():
            out = fn()
        print(f"  {name} ->\n{describe(out, 2)}")
    except Exception as exc:
        print(f"  {name} -> ERROR {type(exc).__name__}: {str(exc)[:300]}")


def probe(registry_name):
    print("=" * 100)
    print(registry_name)
    print("=" * 100)
    model = spfm.mlflow.load_model(registry_name)
    print(f"type: {type(model).__module__}.{type(model).__qualname__}")
    print(f"mro: {[c.__qualname__ for c in type(model).__mro__][:8]}")
    if not isinstance(model, torch.nn.Module):
        print(f"NOT an nn.Module; attributes: {[a for a in dir(model) if not a.startswith('_')][:60]}")
        for attr in ("model", "backbone", "encoder", "unwrap_python_model", "get_raw_model"):
            if hasattr(model, attr):
                print(f"  has .{attr}: {type(getattr(model, attr))}")
        return
    model.eval()
    for attr in ATTRS:
        if hasattr(model, attr):
            value = getattr(model, attr)
            if torch.is_tensor(value):
                value = f"Tensor{tuple(value.shape)}"
            print(f"  .{attr} = {str(value)[:400]}")
    print("  children:", [(n, type(m).__name__) for n, m in model.named_children()])
    for name in ("patch_embed", "embeddings"):
        sub = getattr(model, name, None)
        if sub is not None:
            print(f"  .{name}: {str(sub)[:400]}")
    print(f"  params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    try:
        print(f"  forward{inspect.signature(model.forward)}")
    except Exception:
        pass
    for c in (3, 1):
        x = torch.randn(2, c, 224, 224)
        try_call(f"forward(x[2,{c},224,224])", lambda x=x: model(x))
    x = torch.randn(2, 3, 224, 224)
    try_call("forward(x[2,3,448,224])", lambda: model(torch.randn(2, 3, 448, 224)))
    for meth in ("forward_features", "get_intermediate_layers", "get_last_selfattention"):
        if hasattr(model, meth):
            try_call(f"{meth}(x)", lambda m=meth: getattr(model, m)(x))
    if hasattr(model, "get_intermediate_layers"):
        try_call("get_intermediate_layers(x, n=1, reshape=True)",
                 lambda: model.get_intermediate_layers(x, n=1, reshape=True))
    print(f"  source file: {inspect.getsourcefile(type(model))}")


def main():
    names = sys.argv[1:] or list(pd.read_csv("models_registry.csv")["registry"])
    print(f"spfm: {spfm.__file__}")
    try:
        print("spfm.mlflow.load_model source:\n" + inspect.getsource(spfm.mlflow.load_model))
    except Exception:
        pass
    for name in names:
        try:
            probe(name)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
