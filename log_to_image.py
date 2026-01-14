import json
import matplotlib.pyplot as plt
import os

def plot_manga_detailed_metrics(log_path, output_image='AAA_output/detailed_loss_analysis.png'):
    # 存储结构：适配 Log 中的双聚类损失
    metrics = {
        'epoch': [],
        'train_total_loss': [], 'test_total_loss': [],
        'train_class_error': [], 'test_class_error': [],
        'train_bbox_loss': [], 'test_bbox_loss': [],
        'train_giou_loss': [], 'test_giou_loss': [],
        'train_rel': [], 'test_rel': [],
        'train_cluster_base': [], 'test_cluster_base': [],     # 基础聚类损失
        'train_cluster_contrast': [], 'test_cluster_contrast': [], # 对比聚类损失
        'test_mAP': [] 
    }

    if not os.path.exists(log_path):
        print(f"Error: {log_path} 不存在")
        return

    with open(log_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'epoch' in data:
                    metrics['epoch'].append(data['epoch'])
                    # 基础损失
                    metrics['train_total_loss'].append(data.get('train_loss', 0))
                    metrics['test_total_loss'].append(data.get('test_loss', 0))
                    metrics['train_class_error'].append(data.get('train_class_error_unscaled', 0))
                    metrics['test_class_error'].append(data.get('test_class_error_unscaled', 0))
                    
                    # 边框损失
                    metrics['train_bbox_loss'].append(data.get('train_loss_bbox_unscaled', 0))
                    metrics['test_bbox_loss'].append(data.get('test_loss_bbox_unscaled', 0))
                    metrics['train_giou_loss'].append(data.get('train_loss_giou_unscaled', 0))
                    metrics['test_giou_loss'].append(data.get('test_loss_giou_unscaled', 0))
                    
                    # 关联损失
                    metrics['train_rel'].append(data.get('train_loss_rel_unscaled', 0))
                    metrics['test_rel'].append(data.get('test_loss_rel_unscaled', 0))

                    # 聚类损失 1: Base Cluster
                    metrics['train_cluster_base'].append(data.get('train_loss_cluster_unscaled', 0))
                    metrics['test_cluster_base'].append(data.get('test_loss_cluster_unscaled', 0))

                    # 聚类损失 2: Contrastive Cluster
                    metrics['train_cluster_contrast'].append(data.get('train_loss_cluster_contrast_unscaled', 0))
                    metrics['test_cluster_contrast'].append(data.get('test_loss_cluster_contrast_unscaled', 0))

                    # mAP
                    coco_res = data.get('test_coco_eval_bbox', [])
                    metrics['test_mAP'].append(coco_res[0] if coco_res else 0)
            except: continue

    # 2. 设置 2x4 画布
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle('Manga-DETR: Comprehensive Multi-Task Analysis', fontsize=24, y=0.98)

    # 绘图配置列表 (标题, 训练键, 测试键, 颜色)
    plot_configs = [
        ('Total Loss', 'train_total_loss', 'test_total_loss', 'tab:purple'),
        ('Class Error (%)', 'train_class_error', 'test_class_error', 'tab:red'),
        ('BBox L1 Loss', 'train_bbox_loss', 'test_bbox_loss', 'tab:orange'),
        ('GIoU Loss', 'train_giou_loss', 'test_giou_loss', 'tab:brown'),
        ('Relation Loss', 'train_rel', 'test_rel', 'tab:blue'),
        ('Base Cluster Loss', 'train_cluster_base', 'test_cluster_base', 'tab:cyan'),
        ('Contrastive Cluster', 'train_cluster_contrast', 'test_cluster_contrast', 'deeppink'),
        ('Test mAP (0.5:0.95)', None, 'test_mAP', 'tab:green'),
    ]

    for i, (title, tr_key, te_key, col) in enumerate(plot_configs):
        row, col_idx = i // 4, i % 4
        ax = axes[row, col_idx]
        
        if tr_key and metrics[tr_key]:
            ax.plot(metrics['epoch'], metrics[tr_key], label='Train', color=col, 
                    marker='o', markersize=4, linewidth=1.5)
        
        if te_key and metrics[te_key]:
            linestyle = '-' if not tr_key else '--'
            marker = 's' if not tr_key else 'x'
            ax.plot(metrics['epoch'], metrics[te_key], label='Test', color=col, 
                    linestyle=linestyle, marker=marker, markersize=4, alpha=0.8)
        
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(frameon=True, fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs(os.path.dirname(output_image), exist_ok=True)
    plt.savefig(output_image, dpi=250)
    plt.close()
    print(f"分析图表已更新至 8 个子图: {output_image}")

if __name__ == "__main__":
    plot_manga_detailed_metrics('AAA_output/log.txt')