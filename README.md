# 学术加速
source /etc/network_turbo

# 配置镜像源
export HF_ENDPOINT=https://hf-mirror.com

# 预训练权重处理
python co_detr_adapt_manga109_classes.py

# 数据集
python AAA_preprocessing/manga109_to_coco_num_classes_3_conddetr.py
因为条件Detr和一般detr不同，没有背景类，所以num_classes不需要+1
之前的代码会“漏掉”多说话人

## 查看数据集中的多说话人文本有多少
python AAA_preprocessing/multi_spk_texts.py 
Dataset              | Total Rels   | Multi-Spk Texts | Max Spk/Text
----------------------------------------------------------------------
instances_test2017.json | 16163        | 115             | 7           
instances_train2017.json | 105732       | 883             | 12          
instances_val2017.json | 10797        | 75              | 4       

# 训练
## C-detr+关系预测+角色聚类+画格检测
我使用了2的梯度累加
python main.py \
    --coco_path AAA_dataset/manga109_coco_reid_enhanced_frame \
    --num_queries 100 \
    --batch_size 1 \
    --epochs 1 \
    --num_workers 4\
    --backbone resnet50 \
    --output_dir AAA_output \
    --resume AAA_preprocessing/conddetr_r50_manga_3.pth

# 评估
python evaluate_all_metrics.py \
    --data_path AAA_dataset/manga109_coco_reid_enhanced_frame \
    --resume AAA_output/checkpoint.pth \
    --num_queries 100 \
    --device cuda

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :   0.02%
  R@50        :   0.02%
  R@100       :   0.02%
  R@text      :   0.02%
  Dist_R@text :   0.00%
------------------------------------------------------------
Character Clustering (P@1):  16.25%
------------------------------------------------------------
0.1          |    33.33% |    33.33% | 
0.2          |    33.33% |    33.33% | 
0.3          |    33.33% |    33.33% | 
0.4          |    33.33% |    33.33% | 
0.5          |    33.33% |    33.33% | 
0.6          |    33.33% |    33.33% | 
0.7          |    37.50% |    50.00% | ⭐ BEST
0.8          |     4.17% |    63.37% | 
0.9          |     4.17% |    63.37% | 
-> Hard samples debug plot saved to: AAA_output/hard_samples_debug.png
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# python evaluate_all_metrics.py     --data_path AAA_dataset/manga109_coco_reid_enhanced_frame     --resume AAA_output/checkpoint.pth     --num_queries 100     --device cuda\
> 
-> Loading ViT via timm: vit_small_patch16_224
loading annotations into memory...
Done (t=0.28s)
creating index...
index created!
Starting Evaluation on 1179 images...
100%|██████████████████████████████████████████████████████████████████████████████████████████████| 1179/1179 [09:37<00:00,  2.04it/s]

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  69.81%
  R@50        : 100.56%
  R@100       : 134.41%
  R@text      :  74.56%
  Dist_R@text :  39.83%
------------------------------------------------------------
Character Clustering (P@1):  84.74%
------------------------------------------------------------
Threshold 0.1  | AMI:   1.97% | NMI:   1.97%
Threshold 0.2  | AMI:   1.97% | NMI:   1.97%
Threshold 0.3  | AMI:   1.97% | NMI:   1.97%
Threshold 0.4  | AMI:   1.97% | NMI:   1.97%
Threshold 0.5  | AMI:   1.97% | NMI:   1.97%
Threshold 0.6  | AMI:   1.97% | NMI:   1.97%
Threshold 0.7  | AMI:   2.29% | NMI:   2.34%
Threshold 0.8  | AMI:   4.41% | NMI:   5.13%
Threshold 0.9  | AMI:  19.36% | NMI:  26.44%
-> Analysis plot saved to AAA_output/similarity_dist.png
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# python evaluate_all_metrics.py     --data_path AAA_dataset/manga109_coco_reid_enhanced_frame     --resume AAA_output/checkpoint.pth     --num_queries 100     --device cuda\
> 
-> Loading ViT via timm: vit_small_patch16_224
loading annotations into memory...
Done (t=0.29s)
creating index...
index created!
Starting Evaluation on 1179 images...
  7%|██████▌                                                                                         | 80/1179 [00:41<08:48,  2.08it/s]
100%|██████████████████████████████████████████████████████████████████████████████████████████████| 1179/1179 [09:25<00:00,  2.08it/s]

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  69.81%
  R@50        : 100.56%
  R@100       : 134.41%
  R@text      :  74.56%
  Dist_R@text :  39.83%
------------------------------------------------------------
Character Clustering (P@1):  84.74%
------------------------------------------------------------
0.1          |     1.97% |     1.97% | 
0.2          |     1.97% |     1.97% | 
0.3          |     1.97% |     1.97% | 
0.4          |     1.97% |     1.97% | 
0.5          |     1.97% |     1.97% | 
0.6          |     1.97% |     1.97% | 
0.7          |     2.29% |     2.34% | 
0.8          |     4.41% |     5.13% | 
0.9          |    19.36% |    26.44% | ⭐ BEST
-> Analysis plot saved to AAA_output/similarity_dist.png
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# 
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# ~
bash: /root: Is a directory
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# python evaluate_all_metrics.py     --data_path AAA_dataset/manga109_coco_reid_enhanced_frame     --resume AAA_output/checkpoint.pth     --num_queries 100     --device cuda
-> Loading ViT via timm: vit_small_patch16_224
loading annotations into memory...
Done (t=0.27s)
creating index...
index created!
Starting Evaluation on 1179 images...
 35%|█████████████████████████████████▌                                                             | 417/1179 [03:31<07:16,  1.75it/s]
100%|██████████████████████████████████████████████████████████████████████████████████████████████| 1179/1179 [09:38<00:00,  2.04it/s]

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  63.41%
  R@50        :  78.05%
  R@100       :  84.99%
  R@text      :  59.92%
  Dist_R@text :   0.00%
------------------------------------------------------------
Character Clustering (P@1):  83.79%
------------------------------------------------------------
Threshold    |       AMI |       NMI | Status
------------------------------------------------------------
0.1          |      1.88% |      1.88% | 
0.2          |      1.88% |      1.88% | 
0.3          |      1.88% |      1.88% | 
0.4          |      1.88% |      1.88% | 
0.5          |      1.88% |      1.88% | 
0.6          |      1.88% |      1.88% | 
0.7          |      7.88% |     10.40% | ⭐ BEST
0.8          |      0.00% |     49.39% | 
0.9          |      0.00% |     49.39% | 
------------------------------------------------------------
-> Analysis plot saved to AAA_output/similarity_dist.png
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# 
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# python evaluate_all_metrics.py     --data_path AAA_dataset/manga109_coco_reid_enhanced_frame     --resume AAA_output/checkpoint.pth     --num_queries 100     --device cuda
-> Loading ViT via timm: vit_small_patch16_224
loading annotations into memory...
Done (t=0.25s)
creating index...
index created!
Starting Evaluation on 1179 images...
100%|██████████████████████████████████████████████████████████████████████████████████████████████| 1179/1179 [09:52<00:00,  1.99it/s]

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  62.70%
  R@50        :  76.31%
  R@100       :  83.05%
  R@text      :  58.30%
  Dist_R@text :  29.42%
------------------------------------------------------------
Character Clustering (P@1):  83.23%
------------------------------------------------------------
Threshold    |       AMI |       NMI | Status
------------------------------------------------------------
0.50         |     2.06% |     2.06% | 
0.60         |     2.06% |     2.06% | 
0.65         |     2.06% |     2.06% | 
0.70         |     6.92% |     9.87% | ⭐ BEST
0.75         |    -0.00% |    48.91% | 
0.80         |    -0.00% |    48.91% | 
0.85         |    -0.00% |    48.91% | 
0.90         |    -0.00% |    48.91% | 
0.95         |    -0.00% |    48.91% | 
------------------------------------------------------------
root@autodl-container-a678428463-10bf22b2:~/autodl-tmp/ConditionalDETR# 