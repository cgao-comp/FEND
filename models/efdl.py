import os
import torch
import tqdm
import time
from .layers import *
from sklearn.metrics import *
from transformers import BertModel
from utils.utils_EFDL import data2gpu, Averager, metrics, Recorder, get_monthly_path, get_tensorboard_writer, \
    process_test_results
from utils.dataloader_EFDL import get_dataloader

from .all_models import VAE
from .all_models import self_loop_attention_GCN
from .all_models import AttentionFusion1
from .all_models import ExpVAE
import random


class EDFLV5Model(torch.nn.Module):
    def __init__(self, config):
        super(EDFLV5Model, self).__init__()

        self.bert_content = BertModel.from_pretrained(config['bert_path']).requires_grad_(False)
        self.bert_FTR = BertModel.from_pretrained(config['bert_path']).requires_grad_(False)

        for name, param in self.bert_content.named_parameters():
            if name.startswith("encoder.layer.11"):
                param.requires_grad = True
            else:
                param.requires_grad = False
        for name, param in self.bert_FTR.named_parameters():
            if name.startswith("encoder.layer.11"):
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.aggregator = MaskAttention(config['emb_dim'])
        self.mlp = MLP(config['emb_dim'], config['model']['mlp']['dims'], config['model']['mlp']['dropout'])

        self.hard_ftr_2_attention = MaskAttention(config['emb_dim'])
        self.hard_mlp_ftr_2 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                            nn.ReLU(),
                                            nn.Linear(config['model']['mlp']['dims'][-1], 1),
                                            nn.Sigmoid()
                                            )
        self.score_mapper_ftr_2 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                                nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                                nn.ReLU(),
                                                nn.Dropout(0.2),
                                                nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                                nn.BatchNorm1d(64),
                                                nn.ReLU(),
                                                nn.Dropout(0.2),
                                                nn.Linear(64, 1),
                                                nn.Sigmoid()
                                                )
        self.score_mapper_RR1 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )

        self.score_mapper_RR2 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )
        self.score_mapper_RR3 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )
        self.score_mapper_FR1 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )
        self.score_mapper_FR2 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )
        self.score_mapper_FR3 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                              nn.BatchNorm1d(64),
                                              nn.ReLU(),
                                              nn.Dropout(0.2),
                                              nn.Linear(64, 1),
                                              nn.Sigmoid()
                                              )
        self.hard_ftr_3_attention = MaskAttention(config['emb_dim'])
        self.hard_mlp_ftr_3 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                            nn.ReLU(),
                                            nn.Linear(config['model']['mlp']['dims'][-1], 1),
                                            nn.Sigmoid()
                                            )
        self.score_mapper_ftr_3 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                                nn.BatchNorm1d(config['model']['mlp']['dims'][-1]),
                                                nn.ReLU(),
                                                nn.Dropout(0.2),
                                                nn.Linear(config['model']['mlp']['dims'][-1], 64),
                                                nn.BatchNorm1d(64),
                                                nn.ReLU(),
                                                nn.Dropout(0.2),
                                                nn.Linear(64, 1),
                                                nn.Sigmoid()
                                                )

        self.simple_ftr_2_attention = MaskAttention(config['emb_dim'])
        self.simple_mlp_ftr_2 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 3))
        self.simple_ftr_3_attention = MaskAttention(config['emb_dim'])
        self.simple_mlp_ftr_3 = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                              nn.ReLU(),
                                              nn.Linear(config['model']['mlp']['dims'][-1], 3))

        self.content_attention = MaskAttention(config['emb_dim'])
        self.real_reason_attention = MaskAttention(config['emb_dim'])
        self.fake_reason_attention = MaskAttention(config['emb_dim'])
        self.simple_mlp_r = nn.Sequential(nn.Linear(config['emb_dim'], config['model']['mlp']['dims'][-1]),
                                          nn.ReLU(),
                                          nn.Linear(config['model']['mlp']['dims'][-1], 2))

        self.co_attention_2 = ParallelCoAttentionNetwork(config['emb_dim'], config['co_attention_dim'], mask_in=True)
        self.co_attention_3 = ParallelCoAttentionNetwork(config['emb_dim'], config['co_attention_dim'], mask_in=True)

        self.cross_attention_content_2 = SelfAttentionFeatureExtract(1, config['emb_dim'])
        self.cross_attention_content_3 = SelfAttentionFeatureExtract(1, config['emb_dim'])

        self.cross_attention_ftr_2 = SelfAttentionFeatureExtract(1, config['emb_dim'])
        self.cross_attention_ftr_3 = SelfAttentionFeatureExtract(1, config['emb_dim'])

    def forward(self, **kwargs):

        return_attn = kwargs.get('return_attn', False)
        content, content_masks = kwargs['content'], kwargs['content_masks']
        RR1, RR1_masks = kwargs['RR1'], kwargs['RR1_masks']
        FR1, FR1_masks = kwargs['FR1'], kwargs['FR1_masks']
        RR2, RR2_masks = kwargs['RR2'], kwargs['RR2_masks']
        FR2, FR2_masks = kwargs['FR2'], kwargs['FR2_masks']
        RR3, RR3_masks = kwargs['RR3'], kwargs['RR3_masks']
        FR3, FR3_masks = kwargs['FR3'], kwargs['FR3_masks']
        content_feature = self.bert_content(content, attention_mask=content_masks)[0]
        RR1_feature = self.bert_FTR(RR1, attention_mask=RR1_masks)[0]
        FR1_feature = self.bert_FTR(FR1, attention_mask=FR1_masks)[0]
        RR2_feature = self.bert_FTR(RR2, attention_mask=RR2_masks)[0]
        FR2_feature = self.bert_FTR(FR2, attention_mask=FR2_masks)[0]
        RR3_feature = self.bert_FTR(RR3, attention_mask=RR3_masks)[0]
        FR3_feature = self.bert_FTR(FR3, attention_mask=FR3_masks)[0]

        RR_feature = torch.cat((RR1_feature, RR2_feature, RR3_feature), dim=1)
        FR_feature = torch.cat((FR1_feature, FR2_feature, FR3_feature), dim=1)

        RR_masks = torch.cat((RR1_masks, RR2_masks, RR3_masks), dim=1)
        FR_masks = torch.cat((FR1_masks, FR2_masks, FR3_masks), dim=1)

        content_feature_1, content_feature_2 = content_feature, content_feature

        mutual_content_RR1, _ = self.cross_attention_content_2(
            content_feature_2, RR1_feature, content_masks)
        expert_RR1 = torch.mean(mutual_content_RR1, dim=1)

        mutual_content_RR2, _ = self.cross_attention_content_2(
            content_feature_2, RR2_feature, content_masks)
        expert_RR2 = torch.mean(mutual_content_RR2, dim=1)

        mutual_content_RR3, _ = self.cross_attention_content_2(
            content_feature_2, RR3_feature, content_masks)
        expert_RR3 = torch.mean(mutual_content_RR3, dim=1)

        mutual_content_FR1, _ = self.cross_attention_content_3(
            content_feature_2, FR1_feature, content_masks)
        expert_FR1 = torch.mean(mutual_content_FR1, dim=1)

        mutual_content_FR2, _ = self.cross_attention_content_3(
            content_feature_2, FR2_feature, content_masks)
        expert_FR2 = torch.mean(mutual_content_FR2, dim=1)

        mutual_content_FR3, _ = self.cross_attention_content_3(
            content_feature_2, FR3_feature, content_masks)
        expert_FR3 = torch.mean(mutual_content_FR3, dim=1)

        mutual_RR1_content, attn_RR1_content = self.cross_attention_ftr_2(
            RR1_feature, content_feature_2, RR1_masks)

        mutual_RR2_content, attn_RR2_content = self.cross_attention_ftr_2(
            RR2_feature, content_feature_2, RR2_masks)

        mutual_RR3_content, attn_RR3_content = self.cross_attention_ftr_2(
            RR3_feature, content_feature_2, RR3_masks)

        mutual_FR1_content, attn_FR1_content = self.cross_attention_ftr_3(
            FR1_feature, content_feature_2, FR1_masks)

        mutual_FR2_content, attn_FR2_content = self.cross_attention_ftr_3(
            FR2_feature, content_feature_2, FR2_masks)

        mutual_FR3_content, attn_FR3_content = self.cross_attention_ftr_3(
            FR3_feature, content_feature_2, FR3_masks)

        mutual_RR_content = torch.cat((mutual_RR1_content, mutual_RR2_content, mutual_RR3_content), dim=1)
        mutual_FR_content = torch.cat((mutual_FR1_content, mutual_FR2_content, mutual_FR3_content), dim=1)
        mutual_RR_content = torch.mean(mutual_RR_content, dim=1)
        mutual_FR_content = torch.mean(mutual_FR_content, dim=1)
        hard_RR_pred = self.hard_mlp_ftr_2(mutual_RR_content).squeeze(1)
        hard_FR_pred = self.hard_mlp_ftr_2(mutual_FR_content).squeeze(1)

        attn_content, _ = self.content_attention(content_feature_1, mask=content_masks)
        attn_RR, _ = self.real_reason_attention(RR_feature, mask=RR_masks)
        attn_FR, _ = self.fake_reason_attention(FR_feature, mask=FR_masks)
        RR_label_pred = self.simple_mlp_r(attn_RR).squeeze(1)
        FR_label_pred = self.simple_mlp_r(attn_FR).squeeze(1)

        reweight_score_RR1 = self.score_mapper_RR1(torch.mean(mutual_RR1_content, dim=1))
        reweight_score_RR2 = self.score_mapper_RR2(torch.mean(mutual_RR2_content, dim=1))
        reweight_score_RR3 = self.score_mapper_RR3(torch.mean(mutual_RR3_content, dim=1))
        reweight_score_FR1 = self.score_mapper_FR1(torch.mean(mutual_FR1_content, dim=1))
        reweight_score_FR2 = self.score_mapper_FR2(torch.mean(mutual_FR2_content, dim=1))
        reweight_score_FR3 = self.score_mapper_FR3(torch.mean(mutual_FR3_content, dim=1))

        reweight_RR1 = reweight_score_RR1 * expert_RR1
        reweight_RR2 = reweight_score_RR2 * expert_RR2
        reweight_RR3 = reweight_score_RR3 * expert_RR3
        reweight_FR1 = reweight_score_FR1 * expert_FR1
        reweight_FR2 = reweight_score_FR2 * expert_FR2
        reweight_FR3 = reweight_score_FR3 * expert_FR3

        all_feature = torch.cat(
            (attn_content.unsqueeze(1), reweight_RR1.unsqueeze(1), reweight_RR2.unsqueeze(1), reweight_RR3.unsqueeze(1),
             reweight_FR1.unsqueeze(1), reweight_FR2.unsqueeze(1), reweight_FR3.unsqueeze(1),),
            dim=1
        )
        final_feature, _ = self.aggregator(all_feature)

        label_pred = self.mlp(final_feature)
        gate_value = torch.concat([
            reweight_score_RR1,
            reweight_score_RR2,
            reweight_score_RR3,
            reweight_score_FR1,
            reweight_score_FR2,
            reweight_score_FR3
        ], dim=1)

        res = {
            'classify_pred': torch.sigmoid(label_pred.squeeze(1)),
            'gate_value': gate_value,
            'final_feature': final_feature,
            'content_feature': attn_content,
            'ftr_2_feature': mutual_RR_content,
            'ftr_3_feature': mutual_FR_content,

            'decoder_z1_True': reweight_RR1,
            'decoder_z2_True': reweight_RR2,
            'decoder_z3_True': reweight_RR3,
            'decoder_z1_False': reweight_FR1,
            'decoder_z2_False': reweight_FR2,
            'decoder_z3_False': reweight_FR3,
        }

        res['expert_RR1'] = expert_RR1
        res['expert_RR2'] = expert_RR2
        res['expert_RR3'] = expert_RR3
        res['expert_FR1'] = expert_FR1
        res['expert_FR2'] = expert_FR2
        res['expert_FR3'] = expert_FR3

        res['reweight_score_RR1'] = reweight_score_RR1
        res['reweight_score_RR2'] = reweight_score_RR2
        res['reweight_score_RR3'] = reweight_score_RR3
        res['reweight_score_FR1'] = reweight_score_FR1
        res['reweight_score_FR2'] = reweight_score_FR2
        res['reweight_score_FR3'] = reweight_score_FR3

        res['hard_ftr_2_pred'] = hard_RR_pred
        res['hard_ftr_3_pred'] = hard_FR_pred

        res['RR_label_pred'] = RR_label_pred
        res['FR_label_pred'] = FR_label_pred
        if return_attn:
            res['attn_content_to_RR1'] = attn_RR1_content
            res['attn_content_to_RR2'] = attn_RR2_content
            res['attn_content_to_RR3'] = attn_RR3_content
            res['attn_content_to_FR1'] = attn_FR1_content
            res['attn_content_to_FR2'] = attn_FR2_content
            res['attn_content_to_FR3'] = attn_FR3_content

        return res


class Trainer():
    def __init__(self,
                 config,
                 writer
                 ):
        self.config = config
        self.writer = writer
        self.num_expert = 2

        self.save_path = os.path.join(
            self.config['save_param_dir'],
            self.config['model_name'] + '_' + self.config['data_name'],
            str(self.config['month']))
        if os.path.exists(self.save_path):
            self.save_param_dir = self.save_path
        else:
            self.save_param_dir = os.makedirs(self.save_path)

    def train(self, logger=None):
        st_tm = time.time()
        writer = self.writer

        if (logger):
            logger.info('start training......from efdl_rebuttal_phase5.py')
        print('\n\n')
        print('==================== start training ==================== from efdl_rebuttal_phase5.py')

        recorder = Recorder(self.config['early_stop'])

        train_path = get_monthly_path(self.config['data_type'], self.config['root_path'], self.config['month'],
                                      'train.json')
        train_loader = get_dataloader(
            train_path,
            self.config['max_len'],
            self.config['batchsize'],
            shuffle=True,
            bert_path=self.config['bert_path'],
            data_type=self.config['data_type'],
            language=self.config['language'],
            sp=False
        )

        val_path = get_monthly_path(self.config['data_type'], self.config['root_path'], self.config['month'],
                                    'val.json')
        val_loader = get_dataloader(
            val_path,
            self.config['max_len'],
            self.config['batchsize'],
            shuffle=False,
            bert_path=self.config['bert_path'],
            data_type=self.config['data_type'],
            language=self.config['language'],
            sp=False
        )

        test_path = get_monthly_path(self.config['data_type'], self.config['root_path'], self.config['month'],
                                     'test.json')
        test_future_loader = get_dataloader(
            test_path,
            self.config['max_len'],
            self.config['batchsize'],
            shuffle=False,
            bert_path=self.config['bert_path'],
            data_type=self.config['data_type'],
            language=self.config['language'],
            sp=False
        )

        ed_tm = time.time()
        print('time cost in model and data loading: {}s'.format(ed_tm - st_tm))

        total_samples = len(train_loader.dataset)
        weights = torch.ones(total_samples).cuda() / total_samples

        self.model = EDFLV5Model(self.config)
        if self.config['use_cuda']:
            self.model = self.model.cuda()
        loss_fn = torch.nn.BCELoss(reduction='none')
        optimizer = torch.optim.Adam(params=self.model.parameters(), lr=self.config['lr'],
                                     weight_decay=self.config['weight_decay'])

        for epoch in range(self.config['epoch']):
            print('---------- epoch {} ----------'.format(epoch))
            self.model.train()
            train_data_iter = tqdm.tqdm(train_loader)
            avg_loss_classify = Averager()

            for step_n, (*batch, batch_original_indices) in enumerate(train_data_iter):
                weight_one_epoch = weights[batch_original_indices].cuda()
                batch_data = data2gpu(
                    batch,
                    self.config['use_cuda'],
                    data_type=self.config['data_type']
                )
                label = batch_data['label']
                batch_sample = label.shape[0]

                hard_ftr_2_label = 1 - label
                hard_ftr_3_label = label

                simple_ftr_2_label = torch.zeros_like(label, dtype=torch.int64).cuda()
                simple_ftr_3_label = torch.ones_like(label, dtype=torch.int64).cuda()

                batch_input_data = {**self.config, **batch_data}

                res = self.model(**batch_input_data)

                loss_classify_seperate = loss_fn(res['classify_pred'], label.float())
                loss_classify = torch.dot(weight_one_epoch, loss_classify_seperate) * total_samples / batch_sample

                decoder_z_text = res['content_feature']
                decoder_z1_True = res['decoder_z1_True']
                decoder_z2_True = res['decoder_z2_True']
                decoder_z3_True = res['decoder_z3_True']
                decoder_z1_False = res['decoder_z1_False']
                decoder_z2_False = res['decoder_z2_False']
                decoder_z3_False = res['decoder_z3_False']
                cos = nn.CosineSimilarity(dim=1)
                batch_size = decoder_z_text.shape[0]
                logits = torch.zeros((batch_size, 4), device=decoder_z_text.device)
                for i in range(batch_size):
                    if label[i] == 0:
                        trues = [decoder_z1_True[i], decoder_z2_True[i], decoder_z3_True[i]]
                        falses = [decoder_z1_False[i], decoder_z2_False[i], decoder_z3_False[i]]
                        chosen_true_idx = random.randrange(3)
                        chosen_true = trues[chosen_true_idx]
                        true_score = res[f'reweight_score_RR{chosen_true_idx + 1}'][i]
                        logits[i][0] = true_score * cos(decoder_z_text[i].unsqueeze(0), chosen_true.unsqueeze(0))
                        logits[i][1] = res['reweight_score_FR1'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          falses[0].unsqueeze(0))
                        logits[i][2] = res['reweight_score_FR2'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          falses[1].unsqueeze(0))
                        logits[i][3] = res['reweight_score_FR3'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          falses[2].unsqueeze(0))

                    else:
                        trues = [decoder_z1_True[i], decoder_z2_True[i], decoder_z3_True[i]]
                        falses = [decoder_z1_False[i], decoder_z2_False[i], decoder_z3_False[i]]
                        chosen_false_idx = random.randrange(3)
                        chosen_false = falses[chosen_false_idx]
                        false_score = res[f'reweight_score_FR{chosen_false_idx + 1}'][i]
                        logits[i][1] = false_score * cos(decoder_z_text[i].unsqueeze(0), chosen_false.unsqueeze(0))
                        logits[i][0] = res['reweight_score_RR1'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          trues[0].unsqueeze(0))
                        logits[i][2] = res['reweight_score_RR2'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          trues[1].unsqueeze(0))
                        logits[i][3] = res['reweight_score_RR3'][i] * cos(decoder_z_text[i].unsqueeze(0),
                                                                          trues[2].unsqueeze(0))

                contrastive_learning_seperate = F.cross_entropy(logits, label, reduction='none')
                contrastive_learning_loss = torch.dot(weight_one_epoch,
                                                      contrastive_learning_seperate) * total_samples / batch_sample

                loss_hard_aux_fn = torch.nn.BCELoss()
                loss_hard_aux = loss_hard_aux_fn(res['hard_ftr_2_pred'],
                                                 hard_ftr_2_label.float()) + loss_hard_aux_fn(
                    res['hard_ftr_3_pred'], hard_ftr_3_label.float())

                loss_simple_aux_fn = torch.nn.CrossEntropyLoss()
                loss_simple_aux = loss_simple_aux_fn(res['RR_label_pred'],
                                                     simple_ftr_2_label.long()) + loss_simple_aux_fn(
                    res['FR_label_pred'], simple_ftr_3_label.long())

                loss1 = self.config['model'][
                            'rationale_usefulness_evaluator_weight'] * loss_hard_aux / self.num_expert
                loss2 = self.config['model']['llm_judgment_predictor_weight'] * loss_simple_aux / self.num_expert

                def compute_kl_loss(p, q, pad_mask=None):
                    p_loss = F.kl_div(F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction='none')
                    q_loss = F.kl_div(F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction='none')

                    if pad_mask is not None:
                        p_loss.masked_fill_(pad_mask, 0.)
                        q_loss.masked_fill_(pad_mask, 0.)

                    p_loss = p_loss.mean()
                    q_loss = q_loss.mean()

                    loss = (p_loss + q_loss) / 2
                    return loss

                loss_kl_TF = compute_kl_loss(res['ftr_2_feature'], res['ftr_3_feature'])

                loss = loss_classify + loss1 + 0.001 * contrastive_learning_loss - 1 * loss_kl_TF

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                avg_loss_classify.add(loss.item())

            print('----- in val progress... -----')
            results, val_aux_info = self.test(val_loader)
            mark = recorder.add(results)
            print()

            writer.add_scalar('month_' + str(self.config['month']) + '/train_loss', avg_loss_classify.item(),
                              global_step=epoch)
            writer.add_scalars('month_' + str(self.config['month']) + '/test', results, global_step=epoch)

            if (logger):
                logger.info('---------- epoch {} ----------'.format(epoch))
                logger.info('train loss classify: {}'.format(avg_loss_classify.item()))
                logger.info('\n')

                logger.info('val loss classify: {}'.format(val_aux_info['val_avg_loss_classify'].item()))

                logger.info('val result: {}'.format(results))
                logger.info('\n')

            if mark == 'save':
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_path, 'parameter_bert.pkl'))
            if mark == 'esc':
                break
            else:
                continue

        test_dir = os.path.join(
            './logs/test/',
            self.config['model_name'] + '_' + self.config['data_name']
        )
        os.makedirs(test_dir, exist_ok=True)
        test_res_path = os.path.join(
            test_dir,
            'month_' + str(self.config['month']) + '.json'
        )

        self.model.load_state_dict(torch.load(os.path.join(self.save_path, 'parameter_bert.pkl')))
        future_results, label, pred, id, ae, acc = self.predict(test_future_loader)

        writer.add_scalars('month_' + str(self.config['month']) + '/test', future_results)

        if (logger):
            logger.info("start testing......")
            logger.info("test score: {}.".format(future_results))
            logger.info("lr: {}, avg test score: {}.\n\n".format(self.config['lr'], future_results['metric']))
        print('test results:', future_results)
        return future_results, os.path.join(self.save_path, 'parameter_bert.pkl'), epoch

    def test(self, dataloader):
        loss_fn = torch.nn.BCELoss()
        pred = []
        label = []
        self.model.eval()
        data_iter = tqdm.tqdm(dataloader)
        avg_loss_classify = Averager()

        for step_n, batch in enumerate(data_iter):
            with torch.no_grad():
                batch_data = data2gpu(
                    batch,
                    self.config['use_cuda'],
                    data_type=self.config['data_type']
                )
                batch_label = batch_data['label']

                batch_input_data = {**self.config, **batch_data}
                res = self.model(**batch_input_data)

                loss_classify = loss_fn(res['classify_pred'], batch_label.float())

                label.extend(batch_label.detach().cpu().numpy().tolist())
                pred.extend(res['classify_pred'].detach().cpu().numpy().tolist())
                avg_loss_classify.add(loss_classify.item())

        aux_info = {
            'val_avg_loss_classify': avg_loss_classify
        }

        return metrics(label, pred), aux_info

    def predict(self, dataloader):
        pred = []
        label = []
        id = []
        ae = []
        accuracy = []
        self.model.eval()

        with torch.no_grad():
            data_iter = tqdm.tqdm(dataloader)
            for step_n, batch in enumerate(data_iter):
                batch_data = data2gpu(
                    batch,
                    self.config['use_cuda'],
                    data_type=self.config['data_type']
                )
                batch_label = batch_data['label']
                cur_labels = batch_label.detach().cpu().numpy().tolist()
                label.extend(cur_labels)

                batch_input_data = {**self.config, **batch_data}
                res = self.model(**batch_input_data)
                pred_model = res['classify_pred'].detach().cpu().numpy().tolist()

                for p in pred_model:
                    if p < 0.5:
                        pred.append(0)
                    else:
                        pred.append(1)

            assert len(pred) == len(label), 'error!'
            ae_list = []
            for index in range(len(label)):
                ae_list.append(abs(pred[index] - label[index]))
            accuracy_list = [1 if ae < 0.5 else 0 for ae in ae_list]
            ae.extend(ae_list)
            accuracy.extend(accuracy_list)

        return metrics(label, pred), label, pred, id, ae, accuracy
