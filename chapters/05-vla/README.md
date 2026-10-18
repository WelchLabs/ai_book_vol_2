# Chapter 5: VLA

Watch the connected video: https://www.youtube.com/watch?v=2mrGMMmrVNE

## Notebook Map

- `05_vla.ipynb`
  - Setup – imports, data, support methods
  - The exodus and building π0 – camera views and π0's joint positions
  - PaliGemma is half a brain? – image patches and prompt tokens, finding the pen, tracking the pen, inside an attention head
  - The action expert – flow matching from noise to actions, brilliant engineering

The notebook downloads episode 0 of the
[`physical-intelligence/aloha_pen_uncap_diverse`](https://huggingface.co/datasets/physical-intelligence/aloha_pen_uncap_diverse)
dataset (about 580 MB). π0 needs a GPU to run, so everything the notebook needs
from the model is cached in `data/vla_cache.npz`. If it isn't present locally,
`05_vla.ipynb` downloads it automatically from the
[`WelchLabs/ai_book_vol_2_data`](https://huggingface.co/datasets/WelchLabs/ai_book_vol_2_data)
dataset on Hugging Face.

`make_cache.py` is the script behind `data/vla_cache.npz`. It needs a CUDA GPU
and [openpi](https://github.com/Physical-Intelligence/openpi) with the
`pi0_aloha_pen_uncap` checkpoint converted to PyTorch (see the script's
docstring for setup):

```
python make_cache.py --checkpoint ~/openpi/pi0_aloha_pen_uncap_pytorch
```
