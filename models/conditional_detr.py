# ------------------------------------------------------------------------
# Conditional DETR model and criterion classes.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------

import math
import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .backbone import build_backbone
from .matcher import build_matcher
from .segmentation import (DETRsegm, PostProcessPanoptic, PostProcessSegm,
                           dice_loss, sigmoid_focal_loss)
from .transformer import build_transformer

# 用于加载 ViT
import torchvision
import timm


class ConditionalDETR(nn.Module):
    """ This is the Conditional DETR module that performs object detection """
    def __init__(self, backbone, transformer, num_classes, num_queries, aux_loss=False):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone
        self.aux_loss = aux_loss
        
        # ================= [Magi 新增模块: 使用 timm 加载 ViT] =================
        # 使用 timm 加载 ViT-Base 模型
        # num_classes=0 表示移除最后的分类层，直接获取特征向量
        model_name = 'vit_small_patch16_224' 
        print(f"-> Loading ViT via timm: {model_name}")
        
        self.crop_encoder = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        # 显式获取特征维度。对于 vit_base_patch16_224，维度通常是 768
        self.crop_dim = self.crop_encoder.num_features 
        
        # 确保 ViT 是可训练的（微调模式）
        for param in self.crop_encoder.parameters():
            param.requires_grad = True
            
        # 角色聚类头: 输入维度 = DETR(256) + ViT(768) = 1024
        fusion_dim = hidden_dim + self.crop_dim
        self.cluster_embed = MLP(fusion_dim, fusion_dim, 256, 3)

        # 说话人关系头: 保持 hidden_dim * 2 (仅使用 DETR 特征)
        self.relation_embed = MLP(hidden_dim * 2, hidden_dim, 2, 3)
        # =====================================================================

        # init prior_prob setting for focal loss
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        # init bbox_mebed
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

    def forward(self, samples: NestedTensor):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x num_classes]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, width, height). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        src, mask = features[-1].decompose()
        assert mask is not None
        hs, reference = self.transformer(self.input_proj(src), mask, self.query_embed.weight, pos[-1])
        
        reference_before_sigmoid = inverse_sigmoid(reference)
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            tmp = self.bbox_embed(hs[lvl])
            tmp[..., :2] += reference_before_sigmoid
            outputs_coord = tmp.sigmoid()
            # 【关键防御】强制确保 w 和 h 大于 0，防止 GIoU 崩溃
            outputs_coord = torch.max(outputs_coord, torch.as_tensor(1e-6, device=outputs_coord.device))
            outputs_coords.append(outputs_coord)
        outputs_coord = torch.stack(outputs_coords)

        outputs_class = self.class_embed(hs)
        
        # 获取最后一层输出用于附加任务
        last_hs = hs[-1]                # [bs, nq, hidden_dim]
        last_boxes = outputs_coord[-1]  # [bs, nq, 4] (cx, cy, w, h) normalized
        bs, nq, hidden_dim = last_hs.shape

        # ================= [Magi 视觉特征提取模块] =================
        # A. 坐标转换：归一化 cxcywh -> 绝对像素 xyxy [cite: 165, 185]
        img_h, img_w = samples.tensors.shape[-2:]
        scale_fct = torch.tensor([img_w, img_h, img_w, img_h], device=last_hs.device).view(1, 1, 4)
        boxes_abs_xyxy = box_ops.box_cxcywh_to_xyxy(last_boxes * scale_fct)

        # B. 裁剪图像 (RoI Align) 并提取特征 [cite: 192, 213]
        rois = [boxes_abs_xyxy[i] for i in range(bs)]
        # 裁剪为 224x224 喂给 ViT [cite: 213]
        crops = torchvision.ops.roi_align(samples.tensors, rois, output_size=(224, 224), spatial_scale=1.0)
        crop_features = self.crop_encoder(crops) # [bs*nq, 768]
        crop_features = crop_features.view(bs, nq, -1) # [bs, nq, 768]

        # ================= [Magi 预测任务模块] =================
        
        # 任务 1: 角色聚类 (Character Clustering)
        # 融合 DETR 上下文和 ViT 局部细节特征 [cite: 166, 194]
        fused_features = torch.cat([last_hs, crop_features], dim=-1) # [bs, nq, fusion_dim]
        # 映射到 Embedding 空间 (身份证向量) [cite: 193]
        cluster_embeddings = self.cluster_embed(fused_features) 
        cluster_embeddings = F.normalize(cluster_embeddings, p=2, dim=-1)
        # 计算相似度矩阵 (N x N) [cite: 193, 1031]
        pred_sim_matrix = torch.bmm(cluster_embeddings, cluster_embeddings.transpose(1, 2))

        # 任务 2: 说话人关联 (Speaker Association)
        # 仅使用 DETR 特征处理空间布局关系 [cite: 197]
        hs_i = last_hs.unsqueeze(2).expand(bs, nq, nq, -1)
        hs_j = last_hs.unsqueeze(1).expand(bs, nq, nq, -1)
        # 成对拼接特征用于关系判定 [cite: 197]
        hs_pair = torch.cat([hs_i, hs_j], dim=-1) # [bs, nq, nq, hidden_dim * 2]
        pred_rels_speaker = self.relation_embed(hs_pair) # [bs, nq, nq, 2]
        
        out = {'pred_logits': outputs_class[-1],
               'pred_boxes': outputs_coord[-1],
                # 将新结果加入输出字典
                'pred_rels_speaker': pred_rels_speaker,
                'pred_rels_cluster': pred_sim_matrix,   # 用于 Loss 1 (MSE)
                'pred_cluster_features': cluster_embeddings # [新增] 用于 Loss 2 (Contrastive)
              }
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]


class SetCriterion(nn.Module):
    """ This class computes the loss for Conditional DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:,:,:-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks.flatten(1)
        target_masks = target_masks.view(src_masks.shape)
        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    # ================= [Magi 新增] 关系/说话人损失 =================
    def loss_relations(self, outputs, targets, indices, num_boxes):
        """
        监督关系矩阵：
        如果 Query i (Text) 和 Query j (Body) 在 GT 中有关系，则分类为 1，否则为 0。
        """
        if 'pred_rels_speaker' not in outputs:
            return {} # 返回空字典，不计算此层的关系损失

        src_rels = outputs['pred_rels_speaker'] # [bs, nq, nq, 2]
        
        loss_rel = 0
        
        for b, (pred_idxs, tgt_idxs) in enumerate(indices):
            # 1. 初始化目标矩阵: 全 0 (无关系)
            # targets[b]['rels'] 存储的是 GT 的索引对 [[gt_idx_1, gt_idx_2], ...]
            gt_rels = targets[b]['rels']
            
            # 我们需要构建一个 [nq, nq] 的 Target Mask，默认为 "无关系(0)"
            # target_rel_map = torch.zeros((self.num_queries, self.num_queries), dtype=torch.long, device=src_rels.device)
            # 修改后（动态获取 nq）：
            nq = src_rels.shape[1] 
            target_rel_map = torch.zeros((nq, nq), dtype=torch.long, device=src_rels.device)
            
            # 2. 建立 GT index -> Pred index 的映射
            gt_to_pred = {gt.item(): pred.item() for gt, pred in zip(tgt_idxs, pred_idxs)}
            
            # 3. 填充正样本
            for rel in gt_rels:
                s_gt, o_gt = rel[0].item(), rel[1].item()
                if s_gt in gt_to_pred and o_gt in gt_to_pred:
                    s_pred = gt_to_pred[s_gt]
                    o_pred = gt_to_pred[o_gt]
                    # 检查索引是否在当前 nq 范围内
                    if s_pred < nq and o_pred < nq:
                        target_rel_map[s_pred, o_pred] = 1
            
            # 4. 计算 CrossEntropy
            # src_rels[b]: [nq, nq, 2] -> permute -> [2, nq, nq]
            # 为了减少计算量，Magi 通常也只计算匹配到的 Query 之间的 Loss
            # 但这里为了简单，我们可以先计算全局，正样本极其稀疏，建议用 Focal Loss
            # 这里先演示标准的 CrossEntropy，你可以稍后换成 Focal
            
            # 展平计算
            loss_rel += F.cross_entropy(src_rels[b].flatten(0, 1), target_rel_map.flatten())

        return {'loss_rel': loss_rel / len(targets)}
    
        # ================= [Magi 新增] 角色聚类损失 =================
    def loss_cluster_sim(self, outputs, targets, indices, num_boxes):
        """
        监督相似度矩阵：
        如果 Query i 和 Query j 匹配到的 GT 拥有相同的 character_id，则相似度应趋向 1。
        否则趋向 0 或 -1。
        """
        if 'pred_rels_cluster' not in outputs:
            return {} # 辅助层不计算聚类损失

        pred_sim = outputs['pred_rels_cluster'] # [bs, nq, nq]
        
        loss_cluster = 0
        
        for b, (pred_idxs, tgt_idxs) in enumerate(indices):
            # 获取当前图片所有 GT 的 character_id
            # 注意：targets[b]['character_ids'] 是我们在 datasets/coco.py 里新加的
            gt_char_ids = targets[b]['character_ids'][tgt_idxs] 
            
            # 找到有效的角色 (id != -1)
            valid_mask = gt_char_ids != -1
            if valid_mask.sum() < 2: 
                continue # 如果图中少于2个角色，无法计算聚类 Loss
                
            # 筛选出匹配到有效角色的 Prediction 索引
            valid_pred_idxs = pred_idxs[valid_mask]
            valid_char_ids = gt_char_ids[valid_mask]
            
            # 构建目标相似度矩阵 [n_valid, n_valid]
            # 如果 id 相同，target = 1, 否则 target = -1 (或 0)
            target_sim = (valid_char_ids.unsqueeze(1) == valid_char_ids.unsqueeze(0)).float()
            target_sim = target_sim * 2 - 1 # 将 {0,1} 映射到 {-1, 1}
            
            # 取出对应的预测相似度子矩阵
            current_pred_sim = pred_sim[b][valid_pred_idxs][:, valid_pred_idxs]
            
            # 计算 MSE Loss
            loss_cluster += F.mse_loss(current_pred_sim, target_sim)
            
        return {'loss_cluster': loss_cluster / len(targets)}
    
    # ================= [Magi 补全] 聚类损失之二：对比损失 =================
    def loss_cluster_contrast(self, outputs, targets, indices, num_boxes):
        """
        SupCon Loss: 拉近同一张图中属于同一角色的 Query 特征，推远不同角色的特征。
        """
        if 'pred_cluster_features' not in outputs:
            return {}

        # [bs, nq, dim]
        features = outputs['pred_cluster_features'] 
        temperature = 0.1 # Magi 论文常用的温度系数
        
        loss_contrast = 0
        valid_batches = 0

        for b, (pred_idxs, tgt_idxs) in enumerate(indices):
            # 1. 获取匹配到的 Ground Truth 角色 ID
            gt_char_ids = targets[b]['character_ids'][tgt_idxs] 
            
            # 2. 过滤掉非角色物体 (假设 -1 代表无身份/背景/文本)
            valid_mask = gt_char_ids != -1
            if valid_mask.sum() < 2: 
                continue # 如果有效角色少于2个，无法计算对比损失，跳过
                
            # 3. 提取有效特征和对应的 Label
            # features[b]: [nq, dim] -> valid_feats: [num_valid, dim]
            valid_pred_idxs = pred_idxs[valid_mask]
            valid_feats = features[b][valid_pred_idxs]
            valid_labels = gt_char_ids[valid_mask]

            # 4. 计算相似度矩阵 (Dot Product)
            # [num_valid, num_valid]
            sim_matrix = torch.matmul(valid_feats, valid_feats.T) / temperature
            
            # 5. 为了数值稳定性，减去最大值
            sim_matrix_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
            sim_matrix = sim_matrix - sim_matrix_max.detach()

            # 6. 构建正样本 Mask (同 ID 为 1，不同 ID 为 0)
            # mask[i, j] = 1 if label[i] == label[j]
            labels_view = valid_labels.contiguous().view(-1, 1)
            mask = torch.eq(labels_view, labels_view.T).float().to(features.device)
            
            # 移除对角线 (自己对自己不算正样本)
            logits_mask = torch.scatter(
                torch.ones_like(mask), 
                1, 
                torch.arange(mask.shape[0]).view(-1, 1).to(features.device), 
                0
            )
            mask = mask * logits_mask

            # 7. 计算 Log-Sum-Exp (分母)
            # exp_logits: [num_valid, num_valid]
            exp_logits = torch.exp(sim_matrix) * logits_mask
            log_prob = sim_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

            # 8. 计算 Mean Log-Likelihood (只计算正样本对)
            # mean_log_prob_pos: 每个样本所有正样本对的 log 概率之和 / 正样本数量
            mask_sum = mask.sum(1)
            # 避免除以 0
            mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)
            
            mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum

            # Loss = -1/N * Sum(Mean Log Prob)
            # 只有那些确实有正样本配对的样本才计入 Loss
            has_positives = mask.sum(1) > 0
            if has_positives.sum() > 0:
                loss = - (mean_log_prob_pos * has_positives.float()).sum() / has_positives.sum()
                loss_contrast += loss
                valid_batches += 1

        if valid_batches > 0:
            return {'loss_cluster_contrast': loss_contrast / valid_batches}
        else:
            return { }

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
            # === Magi 的三个额外 Loss ===
            'relations': self.loss_relations,           # 关系 (CE)
            'cluster_sim': self.loss_cluster_sim,       # 聚类1 (MSE)
            'cluster_contrast': self.loss_cluster_contrast # 聚类2 (SupCon)
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 100, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
        
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]

        return results


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build(args):
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    num_classes = 3 if args.dataset_file != 'coco' else 3
    if args.dataset_file == "coco_panoptic":
        # for panoptic, we just add a num_classes that is large enough to hold
        # max_obj_id + 1, but the exact value doesn't really matter
        num_classes = 3
    device = torch.device(args.device)

    backbone = build_backbone(args)

    transformer = build_transformer(args)

    model = ConditionalDETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )
    if args.masks:
        model = DETRsegm(model, freeze_detr=(args.frozen_weights is not None))
    matcher = build_matcher(args)
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    
    # ================= [Magi 新增] 添加新任务的权重 =================
    # 这里我们直接硬编码为 1.0，或者你可以去 main.py 添加对应的参数再在这里引用
    weight_dict['loss_rel'] = 1.0                # 关系损失 (Speaker)
    weight_dict['loss_cluster_sim'] = 1.0        # 聚类损失1 (MSE)
    weight_dict['loss_cluster_contrast'] = 1.0   # 聚类损失2 (SupCon)
    # ============================================================
    
    if args.masks:
        weight_dict["loss_mask"] = args.mask_loss_coef
        weight_dict["loss_dice"] = args.dice_loss_coef
#     # TODO this is a hack
#     if args.aux_loss:
#         aux_weight_dict = {}
#         for i in range(args.dec_layers - 1):
#             aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
#         weight_dict.update(aux_weight_dict)

#     losses = ['labels', 'boxes', 'cardinality']
    
    # 处理辅助损失 (Aux Loss) - 这段代码会自动把上面加的权重也复制给中间层
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    # === 修改 losses 列表，加入新任务的名字 ===
    losses = ['labels', 'boxes', 'cardinality', 'relations', 'cluster_sim', 'cluster_contrast']
    # ============================================================
    
    if args.masks:
        losses += ["masks"]
    criterion = SetCriterion(num_classes, matcher=matcher, weight_dict=weight_dict,
                             focal_alpha=args.focal_alpha, losses=losses)
    criterion.to(device)
    postprocessors = {'bbox': PostProcess()}
    if args.masks:
        postprocessors['segm'] = PostProcessSegm()
        if args.dataset_file == "coco_panoptic":
            is_thing_map = {i: i <= 90 for i in range(201)}
            postprocessors["panoptic"] = PostProcessPanoptic(is_thing_map, threshold=0.85)

    return model, criterion, postprocessors
