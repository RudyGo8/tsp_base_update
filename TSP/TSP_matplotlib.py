import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from matplotlib import pyplot as plt
import os
from Actor import Model
from create_tsp_instance import reward1  # 自定义模块
from torch_geometric.utils import to_dense_adj

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 可视化函数
def plot_tsp(xy, tour, title):
    plt.figure(figsize=(8, 8))
    plt.scatter(xy[:, 0], xy[:, 1], c='blue', label='Nodes')  # 所有节点
    plt.scatter(xy[0, 0], xy[0, 1], c='red', s=100, label='Start')  # 起点
    for i in range(len(tour) - 1):
        plt.plot(xy[tour[i:i + 2], 0], xy[tour[i:i + 2], 1], c='black')
        plt.annotate('', xy=(xy[tour[i + 1], 0], xy[tour[i + 1], 1]),
                     xytext=(xy[tour[i], 0], xy[tour[i], 1]),
                     arrowprops=dict(facecolor='green', edgecolor='black', arrowstyle='->', lw=1.5))
    plt.plot([xy[tour[-1], 0], xy[tour[0], 0]], [xy[tour[-1], 1], xy[tour[0], 1]], c='green')  # 封闭环
    plt.title(title, family='Times New Roman')
    plt.legend()
    plt.grid()
    plt.show()


# 创建推理数据
def create_inference_data(filepath, n_nodes):
    data = np.loadtxt(filepath, dtype=float, delimiter=',').reshape(-1, n_nodes, 2)
    xy = data[np.random.randint(0, len(data))]
    edges = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2).reshape(-1, 1)

    edge_index = torch.LongTensor([[i, j] for i in range(n_nodes) for j in range(n_nodes)]).t()
    edge_attr = torch.tensor(edges, dtype=torch.float)

    graph_data = Data(x=torch.tensor(xy, dtype=torch.float), edge_index=edge_index, edge_attr=edge_attr)
    return graph_data, xy


# 推理函数
def infer_tsp(model_path, test_data_path, n_nodes, greedy=True):
    # 加载模型
    agent = Model(2, 128, 1, 16, conv_laysers=4).to(device)
    agent.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    agent.eval()

    # 创建推理数据
    graph_data, xy = create_inference_data(test_data_path, n_nodes)
    data_loader = DataLoader([graph_data], batch_size=1)

    # 推理
    with torch.no_grad():
        batch = next(iter(data_loader)).to(device)
        if greedy:
            tour, _, _ = agent(batch, n_nodes, True)
            title = f"Greedy Decoding - {n_nodes} Nodes"
        else:
            best_cost, best_tour = float('inf'), None
            for _ in range(1280):  # 采样次数
                tour, _, _ = agent(batch, n_nodes, False, T=1.5)
                cost = reward1(batch.x, tour, n_nodes)
                if cost < best_cost:
                    best_cost = cost
                    best_tour = tour
            tour = best_tour
            title = f"Sampling Decoding - {n_nodes} Nodes"

    # 转换为可视化形式
    tour = tour.squeeze(0).cpu().numpy()
    plot_tsp(xy, tour, title)


# 运行推理
if __name__ == "__main__":
    n_nodes = 100
    greedy_decoding = True  # 修改为 False 切换到采样解码
    model_path = "trained/100/actor.pt"  # 模型路径
    test_data_path = "./test_data/tsp100_test_data.csv"  # 测试数据路径

    infer_tsp(model_path, test_data_path, n_nodes, greedy=greedy_decoding)
