import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

import torch
import random
import pandas as pd
import json
import numpy as np
import nltk
import jieba
from transformers import BertTokenizer
from torch.utils.data import TensorDataset, DataLoader
from datetime import datetime

label_dict = {
    "real": 0,
    "fake": 1,
    0: 0,
    1: 1
}

label_dict_ftr_pred = {
    "real": 0,
    "fake": 1,
    "other": 2,
    0: 0,
    1: 1,
    2: 2
}


def word2input(texts, max_len, tokenizer):
    token_ids = []
    for i, text in enumerate(texts):
        token_ids.append(
            tokenizer.encode(text, max_length=max_len, add_special_tokens=True, padding='max_length',
                             truncation=True))
    token_ids = torch.tensor(token_ids)
    masks = torch.zeros(token_ids.shape)
    mask_token_id = tokenizer.pad_token_id
    for i, tokens in enumerate(token_ids):
        masks[i] = (tokens != mask_token_id)
    return token_ids, masks


def get_dataloader(path, max_len, batch_size, shuffle, bert_path, data_type, language, sp):
    tokenizer = BertTokenizer.from_pretrained(bert_path)

    if data_type == 'rationale':
        data_list = json.load(open(path, 'r', encoding='utf-8'))
        df_data = pd.DataFrame(columns=('content', 'label'))
        cut_num = 0
        for item in data_list:

            if item['label'] == 'fake' and sp == True:
                if cut_num < 2873 * 0.3:
                    cut_num += 1
                    continue

            tmp_data = {}

            tmp_data['content'] = item['content']
            tmp_data['label'] = item['label']
            tmp_data['id'] = item['source_id']

            tmp_data['RR1'] = item['real_reson_1']
            tmp_data['FR1'] = item['fake_reson_1']

            tmp_data['RR2'] = item['real_reson_2']
            tmp_data['FR2'] = item['fake_reson_2']

            tmp_data['RR3'] = item['real_reson_3']
            tmp_data['FR3'] = item['fake_reson_3']

            tmp_data['FTR_2_pred'] = item['td_pred']
            tmp_data['FTR_3_pred'] = item['cs_pred']

            tmp_data['FTR_2_acc'] = item['td_acc']
            tmp_data['FTR_3_acc'] = item['cs_acc']

            df_data = pd.concat([df_data, pd.DataFrame([tmp_data])], ignore_index=True)

        content = df_data['content'].to_numpy()
        label = torch.tensor(df_data['label'].apply(lambda c: label_dict[c]).astype(int).to_numpy())
        id = torch.tensor(df_data['id'].to_numpy())

        FTR_2_pred = torch.tensor(df_data['FTR_2_pred'].apply(lambda c: label_dict_ftr_pred[c]).astype(int).to_numpy())
        FTR_3_pred = torch.tensor(df_data['FTR_3_pred'].apply(lambda c: label_dict_ftr_pred[c]).astype(int).to_numpy())

        FTR_2_acc = torch.tensor(df_data['FTR_2_acc'].astype(int).to_numpy())
        FTR_3_acc = torch.tensor(df_data['FTR_3_acc'].astype(int).to_numpy())

        RR1 = df_data['RR1'].to_numpy()
        FR1 = df_data['FR1'].to_numpy()

        RR2 = df_data['RR2'].to_numpy()
        FR2 = df_data['FR2'].to_numpy()

        RR3 = df_data['RR3'].to_numpy()
        FR3 = df_data['FR3'].to_numpy()

        content_token_ids, content_masks = word2input(content, max_len, tokenizer)

        RR1_token_ids, RR1_masks = word2input(RR1, max_len, tokenizer)
        FR1_token_ids, FR1_masks = word2input(FR1, max_len, tokenizer)

        RR2_token_ids, RR2_masks = word2input(RR2, max_len, tokenizer)
        FR2_token_ids, FR2_masks = word2input(FR2, max_len, tokenizer)

        RR3_token_ids, RR3_masks = word2input(RR3, max_len, tokenizer)
        FR3_token_ids, FR3_masks = word2input(FR3, max_len, tokenizer)

        df_data['original_index'] = range(len(df_data))
        original_indices = torch.tensor(df_data['original_index'].to_numpy())

        dataset = TensorDataset(content_token_ids,
                                content_masks,
                                FTR_2_pred,
                                FTR_2_acc,
                                FTR_3_pred,
                                FTR_3_acc,
                                RR1_token_ids,
                                RR1_masks,
                                FR1_token_ids,
                                FR1_masks,
                                RR2_token_ids,
                                RR2_masks,
                                FR2_token_ids,
                                FR2_masks,
                                RR3_token_ids,
                                RR3_masks,
                                FR3_token_ids,
                                FR3_masks,
                                label,
                                id,
                                original_indices,
                                )

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=1,
            pin_memory=False,
            shuffle=shuffle
        )
        return dataloader
    else:
        print('No match data type!')
        exit()
