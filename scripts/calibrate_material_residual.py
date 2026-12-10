#!/usr/bin/env python3
"""Tune a frozen residual's scale on January validation, then score held positions."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from run_lichess_value_study import ValueModel, load, material_base, xy

MENU=(0.,.0625,.125,.25,.5,1.)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--january",required=True,type=Path)
    p.add_argument("--february",required=True,type=Path)
    p.add_argument("--models",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    first=load(a.january)[0]
    second=load(a.february)[0]
    keys={r["board_key"] for r in first}
    groups={"validation":xy([r for r in first if r["split"]=="validation"]),
            "january_test":xy([r for r in first if r["split"]=="test"]),
            "february":xy([r for r in second if r["board_key"] not in keys])}
    out={"protocol":"flynet-residual-scale-diagnostic-v1","posthoc":True,"menu":MENU,"models":[]}
    for seed in (1701,2083):
        m=ValueModel(True).eval()
        m.load_state_dict(load_file(str(a.models/f"{seed}-human_residual.safetensors")))
        def error(pair,scale):
            x,y=pair
            z=torch.tanh(material_base(x)+scale*m.net(x).squeeze(-1))
            return float((z-y).abs().mean())
        errors=[error(groups["validation"],s) for s in MENU]
        best=MENU[min(range(len(MENU)),key=errors.__getitem__)]
        score={group:{"material_only":error(pair,0.),"calibrated":error(pair,best),
                      "full_residual":error(pair,1.)} for group,pair in groups.items()}
        out["models"].append({"seed":seed,"chosen_scale":best,"validation_menu_mae":errors,"mae":score})
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
