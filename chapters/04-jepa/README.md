# Chapter 4: JEPA

Watch the connected videos:

- Part 1: https://www.youtube.com/watch?v=kYkIdXwW2AE
- Part 2: https://www.youtube.com/watch?v=v_jDvpEGTIg

## Notebook Map

- `04_jepa.ipynb`
  - Setup – imports, data, support methods
  - LeWorldModel – PushT episodes, an imagined world, playing an imagined game, making plans with CEM

The notebook explores [LeWorldModel](https://github.com/lucas-maes/le-wm), a
JEPA world model trained from pixels on the PushT game. Everything the notebook
needs from the model and from the 46 GB PushT dataset is cached in
`data/jepa_cache.npz`. If it isn't present locally, `04_jepa.ipynb` downloads it
automatically from the
[`WelchLabs/ai_book_vol_2_data`](https://huggingface.co/datasets/WelchLabs/ai_book_vol_2_data)
dataset on Hugging Face.

`make_cache.py` is the script behind `data/jepa_cache.npz`. It needs
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), the
[`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht)
dataset, and the adapter and decoder checkpoints that map embeddings back to
images (see the script's docstring for setup):

```
python make_cache.py --dataset ~/.stable-wm/pusht_expert_train.h5 --adapter adapter_weights.pt --decoder decoder_mc_10_epochs.pt
```
