import os
import json
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import argparse
import math

# 基础工具
from util import box_ops
from models import build_model
from datasets.coco import make_coco_transforms
from pycocotools.coco import COCO

# 聚类相关
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score
from scipy.sparse.csgraph import connected_components
import matplotlib.pyplot as plt

# 在脚本中静默警告
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    parser = get_main_args_parser()
    parser.add_argument('--data_path', type=str, required=True, help='测试集根路径')
    parser.add_argument('--conf_thresh', type=float, default=0.3, help='检测框置信度阈值')
    # 细化阈值区间：根据你之前 0.7-0.9 波动大的情况，增加了高频区间
    parser.add_argument('--clu_thresholds', nargs='+', type=float, 
                        default=[0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95], help='聚类阈值')
    return parser

@torch.no_grad()
def evaluate():
    parser = get_args_parser()
    args = parser.parse_args()
    args.masks = False
    device = torch.device(args.device)

    # 1. 初始化模型
    model, _, _ = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    # 2. 初始化数据
    ann_path = os.path.join(args.data_path, 'annotations/instances_test2017.json')
    coco_gt = COCO(ann_path)
    with open(ann_path, 'r') as f:
        full_data = json.load(f)
    
    ann_id_map = {ann['id']: ann for ann in full_data['annotations']}
    img_id_to_speaker_rels = {}
    for rel in full_data.get('relations', []):
        img_id = ann_id_map[rel['subject_id']]['image_id']
        img_id_to_speaker_rels.setdefault(img_id, []).append((rel['subject_id'], rel['object_id']))

    sgg_metrics = {'R@20': [], 'R@50': [], 'R@100': [], 'R@text': [], 'Dist_R@text': []}
    cluster_results = {t: {'AMI': [], 'NMI': []} for t in args.clu_thresholds}
    p1_metrics, all_pos_similarities, all_neg_similarities = [], [], []
    
    transform = make_coco_transforms('val')

    print(f"Starting Evaluation on {len(coco_gt.getImgIds())} images...")
    for img_id in tqdm(coco_gt.getImgIds()):
        img_info = coco_gt.loadImgs(img_id)[0]
        gt_anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))
        img_path = os.path.join(args.data_path, 'test2017', img_info['file_name'])
        img_raw = Image.open(img_path).convert("RGB")
        w, h = img_raw.size
        img_tensor, _ = transform(img_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        outputs = model(img_tensor)
        probs = outputs['pred_logits'][0].softmax(-1)
        scores, labels = probs.max(-1)
        pred_boxes = outputs['pred_boxes'][0]
        
        pred_rels_speaker = outputs['pred_rels_speaker'][0].softmax(-1)[:, :, 1]
        pred_rels_cluster = outputs['pred_rels_cluster'][0].sigmoid()

        body_qs = torch.where((labels == 0) & (scores > args.conf_thresh))[0].cpu().tolist()
        text_qs = torch.where((labels == 1) & (scores > args.conf_thresh))[0].cpu().tolist()
        
        query_to_gt, query_to_char_id = {}, {}
        for q in (body_qs + text_qs):
            q_box = box_ops.box_cxcywh_to_xyxy(pred_boxes[q].cpu()) * torch.tensor([w, h, w, h])
            best_iou, best_id, best_char = 0.3, -1, -1
            for ann in gt_anns:
                x, y, bw, bh = ann['bbox']
                gt_box = torch.tensor([x, y, x + bw, y + bh])
                iou = box_ops.box_iou(q_box.unsqueeze(0), gt_box.unsqueeze(0))[0][0].item()
                if iou > best_iou:
                    best_iou, best_id, best_char = iou, ann['id'], ann.get('character_id', -1)
            query_to_gt[q], query_to_char_id[q] = best_id, best_char

        # --- B. 说话人关系指标 ---
        gt_spk = img_id_to_speaker_rels.get(img_id, [])
        if gt_spk and text_qs and body_qs:
            gt_spk_set = set(gt_spk)
            all_pairs = [(pred_rels_speaker[t, b].item(), t, b) for t in text_qs for b in body_qs]
            all_pairs.sort(key=lambda x: x[0], reverse=True)
            
            for K in [20, 50, 100]:
                seen_gt_in_k = set()
                for _, t, b in all_pairs[:K]:
                    pair = (query_to_gt.get(t, -1), query_to_gt.get(b, -1))
                    if pair in gt_spk_set: seen_gt_in_k.add(pair)
                sgg_metrics[f'R@{K}'].append(len(seen_gt_in_k) / len(gt_spk))
            
            correct_text, correct_dist = 0, 0
            seen_gt_text, seen_gt_dist = set(), set()
            for t_q in text_qs:
                t_gt = query_to_gt.get(t_q, -1)
                if t_gt == -1: continue
                targets = [rel[1] for rel in gt_spk if rel[0] == t_gt]
                if not targets: continue
                
                # Model Base
                best_b_q = body_qs[torch.argmax(pred_rels_speaker[t_q, body_qs]).item()]
                if query_to_gt.get(best_b_q) in targets:
                    if (t_gt, query_to_gt.get(best_b_q)) not in seen_gt_text:
                        correct_text += 1
                        seen_gt_text.add((t_gt, query_to_gt.get(best_b_q)))
                
                # Distance Base: 【修正关键】乘以像素宽高
                t_xy = pred_boxes[t_q, :2].cpu().numpy() * [w, h]
                dists = []
                for b_q in body_qs:
                    b_xy = pred_boxes[b_q, :2].cpu().numpy() * [w, h]
                    dists.append(np.linalg.norm(t_xy - b_xy))
                
                dist_idx = np.argmin(dists)
                b_dist_gt = query_to_gt.get(body_qs[dist_idx])
                if b_dist_gt in targets:
                    if (t_gt, b_dist_gt) not in seen_gt_dist:
                        correct_dist += 1
                        seen_gt_dist.add((t_gt, b_dist_gt))

            sgg_metrics['R@text'].append(correct_text / len(gt_spk))
            sgg_metrics['Dist_R@text'].append(correct_dist / len(gt_spk))

        # --- C. 角色聚类指标 ---
        matched_bodies = [q for q in body_qs if query_to_char_id.get(q, -1) != -1]
        if len(matched_bodies) >= 2:
            p1_hits = 0
            for b_q in matched_bodies:
                scores_clu = pred_rels_cluster[b_q].clone()
                scores_clu[b_q] = -999
                m_idx = matched_bodies[torch.argmax(scores_clu[matched_bodies]).item()]
                if query_to_char_id[b_q] == query_to_char_id[m_idx]: p1_hits += 1
            p1_metrics.append(p1_hits / len(matched_bodies))

            sub_mat = pred_rels_cluster[matched_bodies][:, matched_bodies].cpu().numpy()
            y_true = [query_to_char_id[q] for q in matched_bodies]
            
            # 统计相似度分布
            iu = np.triu_indices(len(matched_bodies), k=1)
            for idx, (r, c) in enumerate(zip(iu[0], iu[1])):
                sim = sub_mat[r, c]
                if y_true[r] == y_true[c]: all_pos_similarities.append(sim)
                else: all_neg_similarities.append(sim)

            for t in args.clu_thresholds:
                adj = (sub_mat > t).astype(int)
                _, y_pred = connected_components(adj, directed=False)
                cluster_results[t]['AMI'].append(adjusted_mutual_info_score(y_true, y_pred))
                cluster_results[t]['NMI'].append(normalized_mutual_info_score(y_true, y_pred))

    # --- 报告生成 ---
    print("\n" + "="*60)
    print("FINAL EVALUATION REPORT")
    print("="*60)
    for k in ['R@20', 'R@50', 'R@100', 'R@text', 'Dist_R@text']:
        print(f"  {k:12}: {np.mean(sgg_metrics[k])*100:6.2f}%" if sgg_metrics[k] else f"  {k:12}: 0.00%")
    
    print("-" * 60)
    p1 = np.mean(p1_metrics)*100 if p1_metrics else 0
    print(f"Character Clustering (P@1): {p1:6.2f}%")
    print("-" * 60)
    
    ami_vals = [np.mean(cluster_results[t]['AMI'])*100 if cluster_results[t]['AMI'] else 0 for t in args.clu_thresholds]
    max_ami = max(ami_vals) if ami_vals else -1

    print(f"{'Threshold':<12} | {'AMI':>9} | {'NMI':>9} | {'Status'}")
    print("-" * 60)
    for i, t in enumerate(args.clu_thresholds):
        m_ami, m_nmi = ami_vals[i], np.mean(cluster_results[t]['NMI'])*100 if cluster_results[t]['NMI'] else 0
        tag = "⭐ BEST" if (abs(m_ami - max_ami) < 1e-6 and m_ami > 0) else ""
        print(f"{t:<12.2f} | {m_ami:8.2f}% | {m_nmi:8.2f}% | {tag}")
    print("-" * 60)

    if all_pos_similarities or all_neg_similarities:
        plt.figure(figsize=(10, 5))
        if all_pos_similarities: plt.hist(all_pos_similarities, bins=50, alpha=0.5, label='Same', color='g')
        if all_neg_similarities: plt.hist(all_neg_similarities, bins=50, alpha=0.5, label='Diff', color='r')
        plt.legend(); plt.savefig("AAA_output/similarity_dist.png")

if __name__ == '__main__':
    evaluate()