"""Export a trained Q-network for the browser game.

    python -m muehle.export_model checkpoint.pt web/model.json

The JSON holds the weights of each linear layer (ReLU between them, none after
the last). web/engine.js runs the same network in the browser.
"""

from __future__ import annotations

import argparse
import json

import torch

FORMAT = "muehle-dqn-mlp-v1"


def export(checkpoint: str, out: str, digits: int = 6) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    weights = [k for k in sd if k.endswith(".weight")]
    layers = []
    for wk in weights:
        w, b = sd[wk].float(), sd[wk[: -len("weight")] + "bias"].float()
        layers.append({
            "in": w.shape[1], "out": w.shape[0],
            "w": [round(v, digits) for v in w.flatten().tolist()],   # row-major: w[o * in + i]
            "b": [round(v, digits) for v in b.tolist()],
        })
    model = {"format": FORMAT, "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
             "layers": layers}
    with open(out, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", default="checkpoint.pt")
    ap.add_argument("out", nargs="?", default="web/model.json")
    args = ap.parse_args(argv)
    m = export(args.checkpoint, args.out)
    sizes = " -> ".join([str(m["layers"][0]["in"])] + [str(l["out"]) for l in m["layers"]])
    print(f"wrote {args.out}: layers {sizes}, step {m['step']}")


if __name__ == "__main__":
    main()
