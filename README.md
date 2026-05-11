# LLM-assisted Fake News Detection with Adaptive Boosting and Contrastive Learning

Official implementation of the paper:

> **LLM-assisted fake news detection with adaptive boosting framework incorporating contrastive learning.**
> Shu Yin, Yuchen Wang, Dongpeng Hou, Wenxin An, Chao Gao, Xianghua Li, Zhen Wang.
> *Information Processing & Management*, 63(7): 104789, 2026.

## Directory layout

```
.
├── README.md
├── requirements.txt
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
├── data/
│   └── en/
│       ├── train.json
│       ├── val.json
│       └── test.json
└── bert-base-uncased/           # local copy of BERT weights & tokenizer
    ├── config.json
    ├── pytorch_model.bin
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── vocab.txt
```

## Requirements

- Python 3.10
- CUDA 11.3
- Install dependencies:

```bash
pip install -r requirements.txt
```

If `bert-base-uncased/pytorch_model.bin` is missing, download it from
<https://huggingface.co/google-bert/bert-base-uncased> and place the files
under `bert-base-uncased/`.

## Data

Each split in `data/en/` is a JSON list of items with at least the following
fields (used by `utils/dataloader_EFDL.py`):

- `content`: the news text
- `real_reson_1`, `real_reson_2`, `real_reson_3`: three LLM-generated rationales
  supporting the *real* judgement
- `fake_reson_1`, `fake_reson_2`, `fake_reson_3`: three LLM-generated rationales
  supporting the *fake* judgement
- `label`: 0 (real) / 1 (fake)
- `source_id`: identifier of the sample

## Run

```bash
bash run.sh
```

or directly:

```bash
python main.py \
  --root_path ./data/en \
  --bert_path ./bert-base-uncased \
  --gpu 0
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

Outputs:

- TensorBoard logs: `./logs/tensorlog/`
- Per-epoch / hyperparameter logs: `./logs/param/`, `./logs/json/`
- Best checkpoint: `./param_model/<model_name>_<data_name>/<month>/parameter_bert.pkl`
- Final test result printed to stdout and stored under `./logs/test/`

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
