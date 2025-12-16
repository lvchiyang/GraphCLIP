"""
实验脚本：验证图结构的有效性

实验设计：
1. 筛选出图塔预测正确的子图
2. 去掉图的信息（边），只保留节点
3. 用只有节点的数据输入给图塔，统计预测正确/错误的比例
4. 对比有图 vs 无图的预测准确率，验证图结构的有效性
"""

import os
import sys

# 调整路径：确保从 experiment/ 目录运行也能正常工作
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # 项目根目录
sys.path.insert(0, project_root)  # 将项目根目录添加到 Python 路径
os.chdir(project_root)  # 切换工作目录到项目根目录

import torch
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from transformers import AutoTokenizer
import json
from tqdm import tqdm
from collections import Counter

from data.load import load_data
from models import GraphCLIP
from utils.args import Arguments
from utils.process import parse_target_data
import torch_geometric.transforms as T


eval_template = {
    'cora': "this paper has a topic on {c}",
    'citeseer': "good paper of {c}",
    'pubmed': "it belongs to {c} research area",
    'arxiv_2023': "it belongs to {c} research area",
    'wikics': "it belongs to {c} research area",
    'photo': "this product belongs to {c}",
    'computer': "is {c} category",
    'history': "this book belongs to {c}",
    'instagram': "{c}",
    'reddit': "{c}"
}


def create_node_only_graph(original_graph):
    """
    创建只有节点（没有边）的图
    
    Args:
        original_graph: 原始图（包含边）
    
    Returns:
        node_only_graph: 只有节点的图（边被移除，只保留自环）
    """
    # 创建只有自环的图（每个节点只连接自己）
    num_nodes = original_graph.x.size(0)
    # 创建自环：每个节点连接自己
    self_loops = torch.arange(num_nodes, dtype=torch.long)
    edge_index = torch.stack([self_loops, self_loops], dim=0)
    
    # 处理 root_n_index（可能是整数或张量）
    if isinstance(original_graph.root_n_index, torch.Tensor):
        root_n_index = original_graph.root_n_index.clone()
    else:
        root_n_index = original_graph.root_n_index
    
    # 处理 batch（如果存在）
    batch = None
    if hasattr(original_graph, 'batch') and original_graph.batch is not None:
        if isinstance(original_graph.batch, torch.Tensor):
            batch = original_graph.batch.clone()
        else:
            batch = original_graph.batch
    
    # 创建新图，保留节点特征、标签等，但替换边
    node_only_graph = Data(
        x=original_graph.x.clone(),
        edge_index=edge_index,
        y=original_graph.y.clone(),
        root_n_index=root_n_index,
        batch=batch
    )
    
    # 重新计算位置编码（基于新的边结构，虽然只有自环）
    # 这样确保位置编码是基于当前图结构的
    transform = T.AddRandomWalkPE(walk_length=32, attr_name='pe')
    node_only_graph = transform(node_only_graph)
    
    return node_only_graph


@torch.no_grad()
def verify_graph_effectiveness(dataset_name, data, target_graph, classes, c_descs, model, tokenizer, device):
    """
    验证图结构的有效性
    
    Args:
        dataset_name: 数据集名称
        data: 完整图数据
        target_graph: 子图列表
        classes: 类别列表
        c_descs: 类别描述列表
        model: GraphCLIP 模型
        tokenizer: 文本编码器
        device: 设备
    
    Returns:
        results: 实验结果字典
    """
    model.eval()
    
    # 准备标签文本
    text_inputs = [eval_template[dataset_name].format(c=c) for c in classes]
    text_inputs = [ti + desc for ti, desc in zip(text_inputs, c_descs)]
    batch_t = tokenizer(text_inputs, truncation=True, padding=True, return_tensors="pt", max_length=512).to(device)
    
    # 编码标签文本（一次性编码，后续复用）
    label_embs = model.encode_text(
        batch_t["input_ids"],
        batch_t['token_type_ids'],
        batch_t["attention_mask"]
    )
    label_embs /= label_embs.norm(dim=-1, keepdim=True)
    
    # 统计变量
    correct_with_graph = []  # 有图时预测正确的样本索引和预测结果
    correct_with_nodes_only = []  # 只有节点时预测正确的样本索引
    incorrect_with_nodes_only = []  # 只有节点时预测错误的样本索引
    
    detailed_results = []
    
    print(f"\n正在分析 {len(target_graph)} 个节点...")
    print("步骤1: 筛选图塔预测正确的样本...")
    
    # 第一步：使用 DataLoader 批量处理，筛选出图塔预测正确的样本
    graph_predictions = {}  # 保存每个样本的图预测结果
    graph_loader = DataLoader(target_graph, batch_size=32, shuffle=False)
    
    graph_idx = 0
    for graph_batch in tqdm(graph_loader, desc="筛选正确样本"):
        graph_batch = graph_batch.to(device)
        
        graph_embs, _ = model.encode_graph(graph_batch)
        graph_embs /= graph_embs.norm(dim=-1, keepdim=True)
        
        similarity_graph = (100.0 * graph_embs @ label_embs.T).softmax(dim=-1)
        preds_graph = similarity_graph.argmax(dim=-1)
        
        # 处理批次中的每个样本
        for i in range(graph_batch.y.size(0)):
            idx = graph_idx + i
            if idx >= len(target_graph):
                break
            
            ground_truth = graph_batch.y[i].item()
            pred_graph = preds_graph[i].item()
            
            # 保存预测结果
            graph_predictions[idx] = pred_graph
            
            # 如果图塔预测正确，记录下来
            if pred_graph == ground_truth:
                correct_with_graph.append(idx)
        
        graph_idx += graph_batch.y.size(0)
    
    print(f"找到 {len(correct_with_graph)} 个图塔预测正确的样本")
    print(f"\n步骤2: 对正确样本进行无图预测...")
    
    # 第二步：对这些正确样本，创建只有节点的图，然后批量处理
    if len(correct_with_graph) > 0:
        correct_graphs = [target_graph[idx] for idx in correct_with_graph]
        node_only_graphs = [create_node_only_graph(graph) for graph in correct_graphs]
        
        node_only_loader = DataLoader(node_only_graphs, batch_size=32, shuffle=False)
        
        correct_idx = 0
        for node_only_batch in tqdm(node_only_loader, desc="无图预测"):
            node_only_batch = node_only_batch.to(device)
            
            node_only_embs, _ = model.encode_graph(node_only_batch)
            node_only_embs /= node_only_embs.norm(dim=-1, keepdim=True)
            
            similarity_nodes_only = (100.0 * node_only_embs @ label_embs.T).softmax(dim=-1)
            preds_nodes_only = similarity_nodes_only.argmax(dim=-1)
            
            # 处理批次中的每个样本
            for i in range(node_only_batch.y.size(0)):
                idx_in_correct = correct_idx + i
                if idx_in_correct >= len(correct_with_graph):
                    break
                
                idx = correct_with_graph[idx_in_correct]
                original_graph = target_graph[idx]
                ground_truth = original_graph.y.item()
                pred_nodes_only = preds_nodes_only[i].item()
                
                # 记录结果
                is_correct = (pred_nodes_only == ground_truth)
                if is_correct:
                    correct_with_nodes_only.append(idx)
                else:
                    incorrect_with_nodes_only.append(idx)
                
                # 保存详细信息
                detailed_results.append({
                    'node_id': idx,
                    'ground_truth': ground_truth,
                    'ground_truth_label': classes[ground_truth],
                    'pred_with_graph': graph_predictions[idx],
                    'pred_with_graph_label': classes[graph_predictions[idx]],
                    'pred_with_nodes_only': pred_nodes_only,
                    'pred_with_nodes_only_label': classes[pred_nodes_only],
                    'is_correct_nodes_only': is_correct,
                    'num_nodes': original_graph.x.size(0),
                    'num_edges_original': original_graph.edge_index.size(1),
                })
            
            correct_idx += node_only_batch.y.size(0)
    
    # 计算统计信息
    total_correct_with_graph = len(correct_with_graph)
    total_correct_with_nodes_only = len(correct_with_nodes_only)
    total_incorrect_with_nodes_only = len(incorrect_with_nodes_only)
    
    accuracy_with_graph = total_correct_with_graph / len(target_graph) if len(target_graph) > 0 else 0
    accuracy_with_nodes_only = total_correct_with_nodes_only / total_correct_with_graph if total_correct_with_graph > 0 else 0
    degradation_rate = total_incorrect_with_nodes_only / total_correct_with_graph if total_correct_with_graph > 0 else 0
    
    results = {
        'dataset': dataset_name,
        'total_nodes': len(target_graph),
        'correct_with_graph': total_correct_with_graph,
        'accuracy_with_graph': accuracy_with_graph,
        'correct_with_nodes_only': total_correct_with_nodes_only,
        'incorrect_with_nodes_only': total_incorrect_with_nodes_only,
        'accuracy_with_nodes_only': accuracy_with_nodes_only,
        'degradation_rate': degradation_rate,
        'detailed_results': detailed_results[:100]  # 只保存前100个详细结果
    }
    
    return results


def main():
    config = Arguments().parse_args()
    seed_everything(88)
    attn_kwargs = {'dropout': 0.0}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    print("加载模型...")
    model = GraphCLIP(384, 1024, 12, attn_kwargs, text_model=config.lm_type)
    model.load_state_dict(torch.load(f"./checkpoints/{config.ckpt}.pt"), strict=False)
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    model.to(device)
    print("模型加载完成")
    
    # 加载数据
    dataset_name = config.target_data.split("+")[0]  # 只处理第一个数据集
    print(f"\n加载数据集: {dataset_name}")
    data, text, classes, c_descs = load_data(dataset_name, seed=0)
    target_graph = parse_target_data(dataset_name, data)
    print(f"数据集加载完成，共 {len(target_graph)} 个节点")
    
    # 执行实验
    results = verify_graph_effectiveness(
        dataset_name, data, target_graph, classes, c_descs,
        model, tokenizer, device
    )
    
    # 输出结果
    print(f"\n{'='*80}")
    print("实验结果：图结构有效性验证")
    print(f"{'='*80}")
    print(f"\n数据集: {results['dataset']}")
    print(f"总节点数: {results['total_nodes']}")
    print(f"\n【有图结构的情况】")
    print(f"  预测正确的样本数: {results['correct_with_graph']}")
    print(f"  准确率: {results['accuracy_with_graph']*100:.2f}%")
    print(f"\n【只有节点（无图结构）的情况】")
    print(f"  预测正确的样本数: {results['correct_with_nodes_only']}")
    print(f"  预测错误的样本数: {results['incorrect_with_nodes_only']}")
    print(f"  准确率: {results['accuracy_with_nodes_only']*100:.2f}%")
    print(f"\n【图结构的影响】")
    print(f"  准确率下降: {(results['accuracy_with_graph'] - results['accuracy_with_nodes_only'])*100:.2f}%")
    print(f"  退化率: {results['degradation_rate']*100:.2f}%")
    print(f"  （在原本预测正确的样本中，去掉图结构后有 {results['degradation_rate']*100:.2f}% 变错了）")
    print(f"{'='*80}\n")
    
    # 显示一些错误样本
    incorrect_samples = [r for r in results['detailed_results'] if not r['is_correct_nodes_only']]
    if incorrect_samples:
        print(f"\n前10个去掉图结构后预测错误的样本：")
        print("-" * 80)
        for i, sample in enumerate(incorrect_samples[:10]):
            print(f"\n样本 #{i+1} (节点ID: {sample['node_id']})")
            print(f"  Ground Truth: {sample['ground_truth_label']}")
            print(f"  有图时预测: ✅ 正确")
            print(f"  无图时预测: {sample['pred_with_nodes_only_label']} ❌ 错误")
            print(f"  子图节点数: {sample['num_nodes']}, 原始边数: {sample['num_edges_original']}")
    
    # 统计各类别的退化情况
    print(f"\n各类别的退化情况：")
    print("-" * 80)
    category_stats = {}
    for sample in results['detailed_results']:
        gt_label = sample['ground_truth_label']
        if gt_label not in category_stats:
            category_stats[gt_label] = {'total': 0, 'correct': 0, 'incorrect': 0}
        category_stats[gt_label]['total'] += 1
        if sample['is_correct_nodes_only']:
            category_stats[gt_label]['correct'] += 1
        else:
            category_stats[gt_label]['incorrect'] += 1
    
    for label, stats in sorted(category_stats.items()):
        acc = stats['correct'] / stats['total'] * 100 if stats['total'] > 0 else 0
        print(f"  {label}: {stats['correct']}/{stats['total']} 正确 ({acc:.1f}%)")
    
    # 保存结果到文件
    output_file = f"graph_effectiveness_{dataset_name}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_file}")


if __name__ == "__main__":
    main()

