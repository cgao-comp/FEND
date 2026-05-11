import os
import argparse
import json
from utils.utils import get_tensorboard_writer

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default='EFDL')
parser.add_argument('--epoch', type=int, default=50)
parser.add_argument('--max_len', type=int, default=170)
parser.add_argument('--early_stop', type=int, default=3)
parser.add_argument('--language', type=str, default='en')
parser.add_argument('--root_path', type=str, default='./data/en')
parser.add_argument('--batchsize', type=int, default=64)
parser.add_argument('--seed', type=int, default=2018)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--emb_dim', type=int, default=768)
parser.add_argument('--co_attention_dim', type=int, default=300)
parser.add_argument('--lr', type=float, default=7e-5)
parser.add_argument('--save_log_dir', type=str, default='./logs')
parser.add_argument('--save_param_dir', type=str, default='./param_model')
parser.add_argument('--param_log_dir', type=str, default='./logs/param')

parser.add_argument('--tensorboard_dir', type=str, default='./logs/tensorlog')
parser.add_argument('--bert_path', type=str, default='./bert-base-uncased')
parser.add_argument('--data_type', type=str, default='rationale')
parser.add_argument('--data_name', type=str, default='en-arg')
parser.add_argument('--eval_mode', type=bool, default=False)

parser.add_argument('--expert_interaction_method', type=str, default='cross_attention')
parser.add_argument('--llm_judgment_predictor_weight', type=float, default=1.2)
parser.add_argument('--rationale_usefulness_evaluator_weight', type=float, default=2)

parser.add_argument('--kd_loss_weight', type=float, default=1)
parser.add_argument('--teacher_path', type=str)
parser.add_argument('--case_study_substring', type=str,
                    default='between Sofia Richie and Scott Disick! The couple were spotted on a date just 3 weeks')
parser.add_argument('--case_study_top_k', type=int, default=12)
parser.add_argument('--case_study_output_dir', type=str, default='./logs/case_study')
parser.add_argument('--case_study_all', type=bool, default=True)

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

from grid_search import Run
import torch
import numpy as np
import random
from models.efdl import EDFLV5Model

seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print('lr: {}; model name: {}; batchsize: {}; epoch: {}; gpu: {};'.format
      (args.lr, args.model_name, args.batchsize, args.epoch, args.gpu))
print('data_type: {}; data_path: {}; data_name: {};'.format
      (args.data_type, args.root_path, args.data_name))

config = {
    'use_cuda': True,
    'seed': args.seed,
    'batchsize': args.batchsize,
    'max_len': args.max_len,
    'early_stop': args.early_stop,
    'language': args.language,
    'root_path': args.root_path,
    'weight_decay': 5e-5,
    'model':
        {
            'mlp': {'dims': [384], 'dropout': 0.2},
            'llm_judgment_predictor_weight': args.llm_judgment_predictor_weight,
            'rationale_usefulness_evaluator_weight': args.rationale_usefulness_evaluator_weight,
            'kd_loss_weight': args.kd_loss_weight
        },
    'emb_dim': args.emb_dim,
    'co_attention_dim': args.co_attention_dim,
    'lr': args.lr,
    'epoch': args.epoch,
    'model_name': args.model_name,
    'seed': args.seed,
    'save_log_dir': args.save_log_dir,
    'save_param_dir': args.save_param_dir,
    'param_log_dir': args.param_log_dir,

    'tensorboard_dir': args.tensorboard_dir,
    'bert_path': args.bert_path,
    'data_type': args.data_type,
    'data_name': args.data_name,
    'eval_mode': args.eval_mode,

    'teacher_path': args.teacher_path,
    'month': 1
}


def run_case_study_attention(config, substring, top_k, output_dir):
    if not substring:
        return
    test_path = os.path.join(config['root_path'], 'test.json')
    with open(test_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    matches = [item for item in data_list if substring in item.get('content', '')]
    if not matches:
        print('case study: no matched content substring.')
        return
    item = matches[0]

    model_path = os.path.join(
        config['save_param_dir'],
        config['model_name'] + '_' + config['data_name'],
        str(config['month']),
        'parameter_bert.pkl'
    )
    if not os.path.exists(model_path):
        print('case study: model path not found:', model_path)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EDFLV5Model(config).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    from utils.dataloader_EFDL import word2input
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(config['bert_path'])
    content_ids, content_mask = word2input([item['content']], config['max_len'], tokenizer)
    rr1_ids, rr1_mask = word2input([item['real_reson_1']], config['max_len'], tokenizer)
    rr2_ids, rr2_mask = word2input([item['real_reson_2']], config['max_len'], tokenizer)
    rr3_ids, rr3_mask = word2input([item['real_reson_3']], config['max_len'], tokenizer)
    fr1_ids, fr1_mask = word2input([item['fake_reson_1']], config['max_len'], tokenizer)
    fr2_ids, fr2_mask = word2input([item['fake_reson_2']], config['max_len'], tokenizer)
    fr3_ids, fr3_mask = word2input([item['fake_reson_3']], config['max_len'], tokenizer)

    with torch.no_grad():
        res = model(
            content=content_ids.to(device),
            content_masks=content_mask.to(device),
            RR1=rr1_ids.to(device),
            RR1_masks=rr1_mask.to(device),
            FR1=fr1_ids.to(device),
            FR1_masks=fr1_mask.to(device),
            RR2=rr2_ids.to(device),
            RR2_masks=rr2_mask.to(device),
            FR2=fr2_ids.to(device),
            FR2_masks=fr2_mask.to(device),
            RR3=rr3_ids.to(device),
            RR3_masks=rr3_mask.to(device),
            FR3=fr3_ids.to(device),
            FR3_masks=fr3_mask.to(device),
        )

    classify_pred = float(res['classify_pred'].item())
    pred_label = 1 if classify_pred >= 0.5 else 0
    test_metrics = {
        'pred_label': pred_label,
        'label': int(item['label']),
        'acc': 1 if pred_label == int(item['label']) else 0,
        'classify_pred': classify_pred,
    }
    print('case study test metrics:', test_metrics)

    case_summary = {
        'content': item['content'],
        'label': item['label'],
        'source_id': item.get('source_id'),
        'match_count': len(matches),
        'truthfulness_reasons': [
            {
                'reason': item['real_reson_1'],
                'reweight_score': float(res['reweight_score_RR1'].item()),
                'expert': float(res['expert_RR1'].mean().item()),
                'reweight': float(res['decoder_z1_True'].mean().item()),
            },
            {
                'reason': item['real_reson_2'],
                'reweight_score': float(res['reweight_score_RR2'].item()),
                'expert': float(res['expert_RR2'].mean().item()),
                'reweight': float(res['decoder_z2_True'].mean().item()),
            },
            {
                'reason': item['real_reson_3'],
                'reweight_score': float(res['reweight_score_RR3'].item()),
                'expert': float(res['expert_RR3'].mean().item()),
                'reweight': float(res['decoder_z3_True'].mean().item()),
            },
        ],
        'falsefulness_reasons': [
            {
                'reason': item['fake_reson_1'],
                'reweight_score': float(res['reweight_score_FR1'].item()),
                'expert': float(res['expert_FR1'].mean().item()),
                'reweight': float(res['decoder_z1_False'].mean().item()),
            },
            {
                'reason': item['fake_reson_2'],
                'reweight_score': float(res['reweight_score_FR2'].item()),
                'expert': float(res['expert_FR2'].mean().item()),
                'reweight': float(res['decoder_z2_False'].mean().item()),
            },
            {
                'reason': item['fake_reson_3'],
                'reweight_score': float(res['reweight_score_FR3'].item()),
                'expert': float(res['expert_FR3'].mean().item()),
                'reweight': float(res['decoder_z3_False'].mean().item()),
            },
        ],
        'classify_pred': float(res['classify_pred'].item()),
    }

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir,
        f"case_study_source_{item.get('source_id', 'unknown')}.json"
    )
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(case_summary, f, indent=2, ensure_ascii=False)
    print('case study saved to:', output_path)
    print(json.dumps(case_summary, indent=2, ensure_ascii=False))


def run_case_study_attentionv2(config, output_dir, batch_size=None):
    test_path = os.path.join(config['root_path'], 'test.json')
    with open(test_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)

    model_path = os.path.join(
        config['save_param_dir'],
        config['model_name'] + '_' + config['data_name'],
        str(config['month']),
        'parameter_bert.pkl'
    )
    if not os.path.exists(model_path):
        print('case study v2: model path not found:', model_path)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EDFLV5Model(config).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    from utils.dataloader_EFDL import word2input
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(config['bert_path'])

    if batch_size is None:
        batch_size = config['batchsize']

    from utils.utils_EFDL import metrics
    label_map = {'real': 0, 'fake': 1}
    results = []
    y_true = []
    y_pred = []
    total = len(data_list)
    for start in range(0, total, batch_size):
        batch_items = data_list[start:start + batch_size]
        content_list = [item['content'] for item in batch_items]
        rr1_list = [item['real_reson_1'] for item in batch_items]
        rr2_list = [item['real_reson_2'] for item in batch_items]
        rr3_list = [item['real_reson_3'] for item in batch_items]
        fr1_list = [item['fake_reson_1'] for item in batch_items]
        fr2_list = [item['fake_reson_2'] for item in batch_items]
        fr3_list = [item['fake_reson_3'] for item in batch_items]

        content_ids, content_mask = word2input(content_list, config['max_len'], tokenizer)
        rr1_ids, rr1_mask = word2input(rr1_list, config['max_len'], tokenizer)
        rr2_ids, rr2_mask = word2input(rr2_list, config['max_len'], tokenizer)
        rr3_ids, rr3_mask = word2input(rr3_list, config['max_len'], tokenizer)
        fr1_ids, fr1_mask = word2input(fr1_list, config['max_len'], tokenizer)
        fr2_ids, fr2_mask = word2input(fr2_list, config['max_len'], tokenizer)
        fr3_ids, fr3_mask = word2input(fr3_list, config['max_len'], tokenizer)

        with torch.no_grad():
            res = model(
                content=content_ids.to(device),
                content_masks=content_mask.to(device),
                RR1=rr1_ids.to(device),
                RR1_masks=rr1_mask.to(device),
                FR1=fr1_ids.to(device),
                FR1_masks=fr1_mask.to(device),
                RR2=rr2_ids.to(device),
                RR2_masks=rr2_mask.to(device),
                FR2=fr2_ids.to(device),
                FR2_masks=fr2_mask.to(device),
                RR3=rr3_ids.to(device),
                RR3_masks=rr3_mask.to(device),
                FR3=fr3_ids.to(device),
                FR3_masks=fr3_mask.to(device),
            )

        for i, item in enumerate(batch_items):
            raw_label = item.get('label')
            if isinstance(raw_label, str):
                label_value = label_map.get(raw_label, raw_label)
            else:
                label_value = int(raw_label)
            y_true.append(label_value)
            y_pred.append(float(res['classify_pred'][i].item()))
            results.append({
                'content': item['content'],
                'label': label_value,
                'source_id': item.get('source_id'),
                'six_reason_gate_value': res['gate_value'][i].detach().cpu().tolist(),
                'truthfulness_reasons': [
                    {
                        'reason': item['real_reson_1'],
                        'reweight_score': float(res['reweight_score_RR1'][i].item()),
                        'expert': float(res['expert_RR1'][i].mean().item()),
                        'reweight': float(res['decoder_z1_True'][i].mean().item()),
                    },
                    {
                        'reason': item['real_reson_2'],
                        'reweight_score': float(res['reweight_score_RR2'][i].item()),
                        'expert': float(res['expert_RR2'][i].mean().item()),
                        'reweight': float(res['decoder_z2_True'][i].mean().item()),
                    },
                    {
                        'reason': item['real_reson_3'],
                        'reweight_score': float(res['reweight_score_RR3'][i].item()),
                        'expert': float(res['expert_RR3'][i].mean().item()),
                        'reweight': float(res['decoder_z3_True'][i].mean().item()),
                    },
                ],
                'falsefulness_reasons': [
                    {
                        'reason': item['fake_reson_1'],
                        'reweight_score': float(res['reweight_score_FR1'][i].item()),
                        'expert': float(res['expert_FR1'][i].mean().item()),
                        'reweight': float(res['decoder_z1_False'][i].mean().item()),
                    },
                    {
                        'reason': item['fake_reson_2'],
                        'reweight_score': float(res['reweight_score_FR2'][i].item()),
                        'expert': float(res['expert_FR2'][i].mean().item()),
                        'reweight': float(res['decoder_z2_False'][i].mean().item()),
                    },
                    {
                        'reason': item['fake_reson_3'],
                        'reweight_score': float(res['reweight_score_FR3'][i].item()),
                        'expert': float(res['expert_FR3'][i].mean().item()),
                        'reweight': float(res['decoder_z3_False'][i].mean().item()),
                    },
                ],
                'classify_pred': float(res['classify_pred'][i].item()),
            })

    all_metrics = metrics(y_true, y_pred)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'case_study_all_test.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    metrics_path = os.path.join(output_dir, 'case_study_all_test_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print('case study v2 saved to:', output_path)
    print('case study v2 metrics:', all_metrics)


if __name__ == '__main__':
    writer = get_tensorboard_writer(config)
    print('before in config')
    print(config)
    best_metric = Run(config=config, writer=writer).main()

    import sys
    sys.exit(0)

    if args.case_study_all:
        run_case_study_attentionv2(config, args.case_study_output_dir)

    save_dir = './logs/log'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, config['data_name'] + '.json')
    with open(save_path, 'w') as file:
        json.dump(best_metric, file, indent=4, ensure_ascii=False)
