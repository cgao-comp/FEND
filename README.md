# LLM-assisted Fake News Detection with Adaptive Boosting and Contrastive Learning

Official implementation of the paper:

> **LLM-assisted fake news detection with adaptive boosting framework incorporating contrastive learning.**
> Shu Yin, Yuchen Wang, Dongpeng Hou, Wenxin An, Chao Gao, Xianghua Li, Zhen Wang.
> *Information Processing & Management*, 63(7): 104789, 2026.

## Directory layout

```
.
├── README.md
├── run.sh
├── main.py                      # entry point
├── grid_search.py               # training dispatcher
├── models/
│   ├── __init__.py
│   ├── efdl.py                  # model + Trainer
│   ├── layers.py                # MLP / MaskAttention / SelfAttentionFeatureExtract / ...
│   └── all_models.py            # VAE / ExpVAE / GCN / AttentionFusion1
├── utils/
│   ├── __init__.py
│   ├── utils.py                 # tensorboard writer helpers
│   ├── utils_EFDL.py            # data2gpu / metrics / Recorder / Averager / ...
│   └── dataloader_EFDL.py       # get_dataloader / word2input
```

Key hyperparameters (see `main.py` for the full list):

| flag | default | description |
| --- | --- | --- |
| `--lr` | `7e-5` | learning rate |
| `--batchsize` | `64` | mini-batch size |
| `--epoch` | `50` | maximum number of epochs |
| `--early_stop` | `3` | early-stopping patience on val macro-F1 |
| `--max_len` | `170` | max token length for content / rationales |
| `--seed` | `2018` | random seed |
| `--llm_judgment_predictor_weight` | `1.2` | weight of the LLM-judgment auxiliary loss |
| `--rationale_usefulness_evaluator_weight` | `2` | weight of the rationale-usefulness auxiliary loss |


## Citation

If you find this work useful, please cite:

```bibtex
@article{yin2026llm,
  title={LLM-assisted fake news detection with adaptive boosting framework incorporating contrastive learning},
  author={Yin, Shu and Wang, Yuchen and Hou, Dongpeng and An, Wenxin and Gao, Chao and Li, Xianghua and Wang, Zhen},
  journal={Information Processing \& Management},
  volume={63},
  number={7},
  pages={104789},
  year={2026},
  publisher={Elsevier}
}
```
