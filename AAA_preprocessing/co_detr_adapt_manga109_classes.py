import torch
import os

# 1. 指定你手动下载并上传的文件路径
local_path = 'conddetr_r50_epoch50.pth'
if not os.path.exists(local_path):
    raise FileNotFoundError(f"找不到文件 {local_path}，请先手动下载并上传到当前目录。")

print(f"正在加载本地权重: {local_path}")
checkpoint = torch.load(local_path, map_location='cpu')

# 2. 定义类别数 (Manga109: Body, Text, Panel 共 3 类)
num_class = 3 

# 3. 处理分类头 (class_embed)
# 移除官方的 91 类分类头，让模型在训练时随机初始化为 3 类
checkpoint_model = checkpoint['model']
for k in list(checkpoint_model.keys()):
    if 'class_embed' in k:
        print(f"移除权重层: {k}")
        del checkpoint_model[k]

# 4. 保存适配后的权重
output_path = f"conddetr_r50_manga_{num_class}.pth"
torch.save(checkpoint, output_path)
print(f"--- 适配成功 ---")
print(f"适配后的权重已保存至: {output_path}")