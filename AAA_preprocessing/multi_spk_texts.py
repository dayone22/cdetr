import json
import os
from collections import Counter

def analyze_manga_relations(file_paths):
    print(f"{'Dataset':<20} | {'Total Rels':<12} | {'Multi-Spk Texts':<15} | {'Max Spk/Text':<12}")
    print("-" * 70)
    
    for path in file_paths:
        if not os.path.exists(path):
            print(f"File not found: {path}")
            continue
            
        with open(path, 'r') as f:
            data = json.load(f)
        
        # 提取所有的关系 (subject_id -> list of object_ids)
        # 注意：这里假设你的 JSON 格式中关系存在于 'relations' 字段
        relations = data.get('relations', [])
        
        # 统计每个 subject (文本框) 拥有的对象 (角色) 数量
        sub_to_objs = {}
        for rel in relations:
            sub = rel['subject_id']
            obj = rel['object_id']
            if sub not in sub_to_objs:
                sub_to_objs[sub] = set()
            sub_to_objs[sub].add(obj)
        
        # 计算统计值
        counts = [len(objs) for objs in sub_to_objs.values()]
        multi_speaker_count = sum(1 for c in counts if c > 1)
        max_speakers = max(counts) if counts else 0
        total_rels = len(relations)
        
        dataset_name = os.path.basename(path)
        print(f"{dataset_name:<20} | {total_rels:<12} | {multi_speaker_count:<15} | {max_speakers:<12}")

if __name__ == "__main__":
    files = [
        "AAA_dataset/manga109_coco_reid_enhanced_frame/annotations/instances_test2017.json",
        "AAA_dataset/manga109_coco_reid_enhanced_frame/annotations/instances_train2017.json",
        "AAA_dataset/manga109_coco_reid_enhanced_frame/annotations/instances_val2017.json"
    ]
    analyze_manga_relations(files)