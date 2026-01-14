import json
import matplotlib.pyplot as plt
import os

def plot_auxiliary_losses_comprehensive(log_path, output_image='AAA_output/auxiliary_loss_analysis_pro.png'):
    layers = ['0', '1', '2', '3', '4', 'final']
    # 增加 GIoU 监控
    metrics = {f'train_ce_{l}': [] for l in layers}
    metrics.update({f'train_bbox_{l}': [] for l in layers})
    metrics.update({f'train_giou_{l}': [] for l in layers})
    metrics['epoch'] = []

    if not os.path.exists(log_path): return

    with open(log_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'epoch' in data:
                    metrics['epoch'].append(data['epoch'])
                    for i in range(5):
                        metrics[f'train_ce_{i}'].append(data.get(f'train_loss_ce_{i}_unscaled', 0))
                        metrics[f'train_bbox_{i}'].append(data.get(f'train_loss_bbox_{i}_unscaled', 0))
                        metrics[f'train_giou_{i}'].append(data.get(f'train_loss_giou_{i}_unscaled', 0))
                    
                    # Final layer (通常不带数字后缀)
                    metrics['train_ce_final'].append(data.get('train_loss_ce_unscaled', 0))
                    metrics['train_bbox_final'].append(data.get('train_loss_bbox_unscaled', 0))
                    metrics['train_giou_final'].append(data.get('train_loss_giou_unscaled', 0))
            except: continue

    # 创建 1x3 的画布，加入 GIoU
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 7))
    colors = ['#ffcccc', '#ff8888', '#ff4444', '#cc0000', '#880000', '#330000']
    
    for idx, l in enumerate(layers):
        label = f'Layer {l}' if l != 'final' else 'Final Layer'
        # CE Loss
        ax1.plot(metrics['epoch'], metrics[f'train_ce_{l}'], label=label, color=colors[idx])
        # BBox Loss
        ax2.plot(metrics['epoch'], metrics[f'train_bbox_{l}'], label=label, color=colors[idx])
        # GIoU Loss
        ax3.plot(metrics['epoch'], metrics[f'train_giou_{l}'], label=label, color=colors[idx])

    ax1.set_title('CE Loss (Classification)'); ax1.grid(True, linestyle='--')
    ax2.set_title('BBox L1 Loss (Location)'); ax2.grid(True, linestyle='--')
    ax3.set_title('GIoU Loss (Shape/IOU)'); ax3.grid(True, linestyle='--')
    ax1.legend(); ax2.legend(); ax3.legend()

    plt.suptitle('Manga-DETR: Multi-Task Decoder Layer-wise Analysis', fontsize=18)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs(os.path.dirname(output_image), exist_ok=True)
    plt.savefig(output_image, dpi=200)
    print(f"增强版中间层分析已生成: {output_image}")

if __name__ == "__main__":
    plot_auxiliary_losses_comprehensive('AAA_output/log.txt')