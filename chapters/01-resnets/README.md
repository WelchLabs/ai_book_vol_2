# Chapter 1: ResNets

Watch the connected video: https://www.youtube.com/watch?v=QgH9sr7G13Q

## Notebook Map

- `01_resnets.ipynb`
  - Setup – imports, models & data, support methods
  - When deep learning stopped working
  - Following the data
  - Probing the model
  - Loss landscapes, and shattered gradients
  - Residual networks
  - ResNets force a new understanding – the residual stream
  - Vision transformers need registers

`train.py` is the training script behind the cached runs in `runs/`. It expects
an ImageNet directory at `data/imagenet/` by default:

```
python train.py
```

You can override either location with relative paths, for example:

```
python train.py --data data/imagenet --out runs
```

If `runs/` isn't present locally, `01_resnets.ipynb` downloads it automatically
from the [`WelchLabs/ai_book_vol_2_data`](https://huggingface.co/datasets/WelchLabs/ai_book_vol_2_data)
dataset on Hugging Face.
