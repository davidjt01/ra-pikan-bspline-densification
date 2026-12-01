"""Load variable-grid revision checkpoints without assuming a uniform final grid."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models import BSplinePIKAN,MLPPINN,ChebyPIKAN


def load_checkpoint(path,device="cpu"):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    cfg=checkpoint["config"];state=checkpoint["state_dict"]
    if cfg["model"]=="bspline":
        model=BSplinePIKAN([2,10,10,1],cfg["grid"],3,(-1.5,1.5)).to(device)
        for i,layer in enumerate(model.layers):
            for d in range(layer.in_features):
                setattr(layer,f"grid_{d}",state[f"layers.{i}.grid_{d}"].clone())
            layer.coef=torch.nn.Parameter(state[f"layers.{i}.coef"].clone())
    elif cfg["model"]=="mlp":model=MLPPINN([2,64,64,64,1]).to(device)
    else:model=ChebyPIKAN([2,10,10,1],degree=5).to(device)
    model.load_state_dict(state,strict=True);model.eval()
    return model,cfg
