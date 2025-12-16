"""
实验脚本：统计图结构对整体准确率的影响

目标：
1. 对所有节点，对比图塔（有图）vs 图塔（无图）
2. 统计去掉边后整体准确率下降了多少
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
    
    # 重新计算位置编码（基于新的边结构）
    transform = T.AddRandomWalkPE(walk_length=32, attr_name='pe')
    node_only_graph = transform(node_only_graph)
    
    return node_only_graph


@torch.no_grad()
def compare_graph_vs_nodes_only(dataset_name, data, target_graph, classes, c_descs, model, tokenizer, device):
    """
    对比图塔（有图）vs 图塔（无图）的整体准确率
    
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
    correct_with_graph = 0
    correct_with_nodes_only = 0
    all_results = []
    
    print(f"\n正在分析 {len(target_graph)} 个节点...")
    print("对比：图塔（有图）vs 图塔（无图）")
    
    # 创建只有节点的图列表
    node_only_graphs = [create_node_only_graph(graph) for graph in target_graph]
    
    # 使用 DataLoader 批量处理，确保维度正确
    graph_loader = DataLoader(target_graph, batch_size=32, shuffle=False)
    node_only_loader = DataLoader(node_only_graphs, batch_size=32, shuffle=False)
    
    graph_idx = 0
    for graph_batch, node_only_batch in zip(tqdm(graph_loader, desc="处理节点"), node_only_loader):
        graph_batch = graph_batch.to(device)
        node_only_batch = node_only_batch.to(device)
        
        # ========== (a) 图塔预测（with graph） ==========
        graph_embs, _ = model.encode_graph(graph_batch)
        graph_embs /= graph_embs.norm(dim=-1, keepdim=True)
        
        similarity_graph = (100.0 * graph_embs @ label_embs.T).softmax(dim=-1)
        preds_graph = similarity_graph.argmax(dim=-1)
        
        # ========== (b) 图塔预测（nodes only，无图） ==========
        node_only_embs, _ = model.encode_graph(node_only_batch)
        node_only_embs /= node_only_embs.norm(dim=-1, keepdim=True)
        
        similarity_nodes_only = (100.0 * node_only_embs @ label_embs.T).softmax(dim=-1)
        preds_nodes_only = similarity_nodes_only.argmax(dim=-1)
        
        # 处理批次中的每个样本
        for i in range(graph_batch.y.size(0)):
            idx = graph_idx + i
            if idx >= len(target_graph):
                break
                
            ground_truth = graph_batch.y[i].item()
            pred_graph = preds_graph[i].item()
            pred_nodes_only = preds_nodes_only[i].item()
            
            is_correct_with_graph = (pred_graph == ground_truth)
            is_correct_with_nodes_only = (pred_nodes_only == ground_truth)
            
            if is_correct_with_graph:
                correct_with_graph += 1
            if is_correct_with_nodes_only:
                correct_with_nodes_only += 1
            
            # 保存所有结果
            all_results.append({
                'node_id': idx,
                'ground_truth': ground_truth,
                'ground_truth_label': classes[ground_truth],
                'pred_with_graph': pred_graph,
                'pred_with_graph_label': classes[pred_graph],
                'pred_with_nodes_only': pred_nodes_only,
                'pred_with_nodes_only_label': classes[pred_nodes_only],
                'is_correct_with_graph': is_correct_with_graph,
                'is_correct_with_nodes_only': is_correct_with_nodes_only,
                'num_nodes': target_graph[idx].x.size(0),
                'num_edges_original': target_graph[idx].edge_index.size(1),
            })
        
        graph_idx += graph_batch.y.size(0)
    
    # 计算统计信息
    total_nodes = len(target_graph)
    accuracy_with_graph = correct_with_graph / total_nodes if total_nodes > 0 else 0
    accuracy_with_nodes_only = correct_with_nodes_only / total_nodes if total_nodes > 0 else 0
    accuracy_drop = accuracy_with_graph - accuracy_with_nodes_only
    
    results = {
        'dataset': dataset_name,
        'total_nodes': total_nodes,
        'correct_with_graph': correct_with_graph,
        'correct_with_nodes_only': correct_with_nodes_only,
        'accuracy_with_graph': accuracy_with_graph,
        'accuracy_with_nodes_only': accuracy_with_nodes_only,
        'accuracy_drop': accuracy_drop,
        'all_results': all_results[:100]  # 只保存前100个详细结果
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
    results = compare_graph_vs_nodes_only(
        dataset_name, data, target_graph, classes, c_descs,
        model, tokenizer, device
    )
    
    # 输出结果
    print(f"\n{'='*80}")
    print("实验结果：图结构对整体准确率的影响")
    print(f"{'='*80}")
    print(f"\n数据集: {results['dataset']}")
    print(f"总节点数: {results['total_nodes']}")
    print(f"\n【有图结构的情况】")
    print(f"  预测正确的样本数: {results['correct_with_graph']}")
    print(f"  准确率: {results['accuracy_with_graph']*100:.2f}%")
    print(f"\n【只有节点（无图结构）的情况】")
    print(f"  预测正确的样本数: {results['correct_with_nodes_only']}")
    print(f"  准确率: {results['accuracy_with_nodes_only']*100:.2f}%")
    print(f"\n【图结构的影响】")
    print(f"  准确率下降: {results['accuracy_drop']*100:.2f}%")
    print(f"  （去掉图结构后，准确率从 {results['accuracy_with_graph']*100:.2f}% 下降到 {results['accuracy_with_nodes_only']*100:.2f}%）")
    print(f"{'='*80}\n")
    
    # 显示一些样本
    changed_samples = [r for r in results['all_results'] 
                      if r['is_correct_with_graph'] != r['is_correct_with_nodes_only']]
    if changed_samples:
        print(f"\n前10个预测结果发生变化的样本：")
        print("-" * 80)
        for i, sample in enumerate(changed_samples[:10]):
            print(f"\n样本 #{i+1} (节点ID: {sample['node_id']})")
            print(f"  Ground Truth: {sample['ground_truth_label']}")
            print(f"  有图时预测: {sample['pred_with_graph_label']} {'✅' if sample['is_correct_with_graph'] else '❌'}")
            print(f"  无图时预测: {sample['pred_with_nodes_only_label']} {'✅' if sample['is_correct_with_nodes_only'] else '❌'}")
    
    # 保存结果到文件
    output_file = f"graph_vs_nodes_only_{dataset_name}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_file}")


if __name__ == "__main__":
    main()

