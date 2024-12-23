# PPO_Model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax
import math
from torch.distributions.categorical import Categorical
import numpy as np
from torch.optim.lr_scheduler import LambdaLR
import time

# from PPORolloutBaselin import RolloutBaseline

INIT = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
max_grad_norm = 2

n_nodes = 20


# device = torch.device('cpu')


class GatConv(MessagePassing):  # 图卷积层  GAT的变种，边特征融合、多头注意力、LeakyReLU激活函数、Dropout正则化
    def __init__(self, in_channels, out_channels, edge_channels,
                 negative_slope=0.2, dropout=0):
        super(GatConv, self).__init__(aggr='add')  # 图卷积的聚合方式为加法

        self.in_channels = in_channels  # 输入节点特征的维度
        self.out_channels = out_channels
        self.negative_slope = negative_slope  # negative_slope 是 LeakyReLU 激活函数中的负斜率，dropout 控制 dropout 的概率
        self.dropout = dropout

        self.fc = nn.Linear(in_channels, out_channels)  # self.fc 是一个 线性层，将输入节点的特征从 in_channels 映射到 out_channels，处理节点特征。
        self.attn = nn.Linear(2 * out_channels + edge_channels,
                              out_channels)  # self.attn 是另一个 线性层，用于计算节点间的注意力系数。输入是节点 i 和节点 j 的特征，以及边的特征，维度是 2 * out_channels + edge_channels，输出是一个 out_channels 维度的值，用来表示注意力的强度。
        if INIT:
            for name, p in self.named_parameters():
                if 'weight' in name:
                    if len(p.size()) >= 2:
                        nn.init.orthogonal_(p, gain=1)  # 对于权重参数（weight），使用 正交初始化，即对参数矩阵进行正交初始化，使得网络训练时的参数更稳定。
                elif 'bias' in name:
                    nn.init.constant_(p, 0)  # 对于偏置参数（bias），使用 零初始化

    def forward(self, x, edge_index, edge_attr, size=None):  # 前向传播
        x = self.fc(x)
        return self.propagate(edge_index, size=size, x=x, edge_attr=edge_attr)

    from torch_geometric.utils import softmax  # 确保导入正确的 softmax 函数

    def message(self, edge_index_i, x_i, x_j, size_i, edge_attr):  # 边特征融合
        x = torch.cat([x_i, x_j, edge_attr], dim=-1)
        alpha = self.attn(x)  # 得到原始的注意力系数 alpha，并通过 LeakyReLU 激活函数进行处理。
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, edge_index_i)  # 移除 size_i 参数，修复类型错误

        # Sample attention coefficients stochastically.
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha

    def update(self, aggr_out):  # 聚合输出
        # 计算加权平均聚合：对所有邻居的特征进行加权平均
        # 注意，我们需要对所有的 alpha 值进行加权平均
        aggr_out = aggr_out.sum(dim=0)  # 求和
        aggr_out = aggr_out / aggr_out.sum(dim=0)  # 除以权重的总和，得到加权平均

        return aggr_out


class Encoder(nn.Module):
    def __init__(self, input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_layers=3):
        super(Encoder, self).__init__()
        self.hidden_node_dim = hidden_node_dim  # 隐藏层节点特征的维度
        self.fc_node = nn.Linear(input_node_dim, hidden_node_dim)  # 一个 全连接层（线性层）\
        self.fc_edge = nn.Linear(input_edge_dim, hidden_edge_dim)  # 1-16 # 全连接层
        self.bn = nn.BatchNorm1d(hidden_node_dim)  # 一个 批量归一化层
        self.be = nn.BatchNorm1d(hidden_edge_dim)  # 一个 批量归一化层

        self.convs1 = nn.ModuleList(  # 创建一个 ModuleList，其中包含多个 GatConv 图卷积层，每个层都有以下三个
            [GatConv(hidden_node_dim, hidden_node_dim, hidden_edge_dim) for i in range(conv_layers)])

        self.fc_res = nn.Linear(hidden_node_dim, hidden_node_dim)

        

        if INIT:
            for name, p in self.named_parameters():
                if 'weight' in name:
                    if len(p.size()) >= 2:
                        nn.init.orthogonal_(p, gain=1)
                elif 'bias' in name:
                    nn.init.constant_(p, 0)

    def forward(self, data):
        batch_size = data.num_graphs

        x = self.fc_node(data.x)
        x = self.bn(x)
        edge_attr = self.fc_edge(data.edge_attr)
        edge_attr = self.be(edge_attr)
        for conv in self.convs1:
            # x = conv(x,data.edge_index)


            x1 = conv(x, data.edge_index, edge_attr)
            # x = x + x1  # 跳跃连接,也被称为残差连接
            x = x + self.fc_res(x1)
            # ***
            # x = F.leaky_relu(x + x1, negative_slope=0.01)
            # ***

        x = x.reshape((batch_size, -1, self.hidden_node_dim))  # 调整它的形状以适应批处理

        return x


class Attention1(nn.Module):  # 多头
    def __init__(self, n_heads, cat, input_dim, hidden_dim):
        super(Attention1, self).__init__()

        self.n_heads = n_heads
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = self.hidden_dim / self.n_heads  # 每个注意力头的维度
        self.norm = 1 / math.sqrt(self.head_dim)  # 注意力权重归一化

        self.w = nn.Linear(input_dim * cat, hidden_dim, bias=False)
        self.k = nn.Linear(input_dim, hidden_dim, bias=False)
        self.v = nn.Linear(input_dim, hidden_dim, bias=False)
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        if INIT:
            for name, p in self.named_parameters():
                if 'weight' in name:
                    if len(p.size()) >= 2:
                        nn.init.orthogonal_(p, gain=1)
                elif 'bias' in name:
                    nn.init.constant_(p, 0)

    def forward(self, state_t, context, mask):
        '''
        :param state_t: (batch_size,1,input_dim*3(GATembeding,fist_node,end_node))
        :param context: （batch_size,n_nodes,input_dim）
        :param mask: selected nodes  (batch_size,n_nodes)
        :return:
        '''
        batch_size, n_nodes, input_dim = context.size()
        Q = self.w(state_t).view(batch_size, 1, self.n_heads, -1)
        K = self.k(context).view(batch_size, n_nodes, self.n_heads, -1)
        V = self.v(context).view(batch_size, n_nodes, self.n_heads, -1)
        Q, K, V = Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)  # 转置

        compatibility = self.norm * torch.matmul(Q, K.transpose(2,
                                                                3))  # (batch_size,n_heads,1,hidden_dim)*(batch_size,n_heads,hidden_dim,n_nodes)
        # (batch_size,n_heads,n_nodes)  # 查询（Q）和键（K）之间的相似度
        compatibility = compatibility.squeeze(2)
        mask = mask.unsqueeze(1).expand_as(compatibility)
        u_i = compatibility.masked_fill(mask.bool(), float("-inf"))  # 兼容性矩阵

        scores = F.softmax(u_i, dim=-1)  # (batch_size,n_heads,n_nodes)
        scores = scores.unsqueeze(2)
        # 矩阵乘法将 scores 和 V 相乘，得到每个头部的输出 out_put
        out_put = torch.matmul(scores, V)  # (batch_size,n_heads,1,n_nodes )*(batch_size,n_heads,n_nodes,head_dim)
        out_put = out_put.squeeze(2).view(batch_size, self.hidden_dim)  # （batch_size,n_heads,hidden_dim）多头注意力机制的最终输出。
        out_put = self.fc(out_put)  # 通过一个全连接层 self.fc 对 out_put 进行最后的线性变换

        return out_put  # (batch_size,hidden_dim)


class ProbAttention(nn.Module):  # 概率注意力
    def __init__(self, n_heads, input_dim, hidden_dim):
        super(ProbAttention, self).__init__()
        self.n_heads = n_heads
        self.input_dim = input_dim  # 输入的特征维度。
        self.hidden_dim = hidden_dim

        self.norm = 1 / math.sqrt(hidden_dim)  # 缩放注意力权重，1/ 防止在计算兼容性分数时数值过大。
        self.k = nn.Linear(input_dim, hidden_dim, bias=False)
        self.mhalayer = Attention1(n_heads, 1, input_dim, hidden_dim)  # 是一个 多头自注意力层
        if INIT:
            for name, p in self.named_parameters():
                if 'weight' in name:
                    if len(p.size()) >= 2:
                        nn.init.orthogonal_(p, gain=1)
                elif 'bias' in name:
                    nn.init.constant_(p, 0)

    def forward(self, state_t, context, mask):
        '''
        :param state_t: (batch_size,1,input_dim*3(GATembeding,fist_node,end_node))
        :param context: （batch_size,n_nodes,input_dim）
        :param mask: selected nodes  (batch_size,n_nodes)
        :return:softmax_score
        '''
        x = self.mhalayer(state_t, context, mask)

        batch_size, n_nodes, input_dim = context.size()
        Q = x.view(batch_size, 1, -1)  # 将 x 转换为一个新的形状 (batch_size, 1, hidden_dim)
        K = self.k(context).view(batch_size, n_nodes, -1)  # 将 context 通过线性变换 self.k 映射到隐藏空间
        compatibility = self.norm * torch.matmul(Q, K.transpose(1, 2))  # (batch_size,1,n_nodes)
        compatibility = compatibility.squeeze(1)
        x = torch.tanh(compatibility)  # 对兼容性矩阵应用 tanh 激活函数
        x = x * 10
        x = x.masked_fill(mask.bool(), float(
            "-inf"))  # 使用掩码（mask）将选择的节点的兼容性得分设置为负无穷大（-inf）。这确保了在 softmax 时，这些节点的权重会被忽略，不会对最终的结果产生影响。

        scores = F.softmax(x, dim=-1)

        return scores


class Decoder1(nn.Module):  # 图神经网络模型中的解码任务
    def __init__(self, input_dim, hidden_dim):
        super(Decoder1, self).__init__()

        super(Decoder1, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # self.cell = torch.nn.GRUCell(input_dim*2, hidden_dim*2, bias=True)
        self.prob = ProbAttention(8, input_dim, hidden_dim)

        self.fc = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self._input = nn.Parameter(torch.Tensor(2 * hidden_dim))
        self._input.data.uniform_(-1, 1)
        if INIT:
            for name, p in self.named_parameters():
                if 'weight' in name:
                    if len(p.size()) >= 2:
                        nn.init.orthogonal_(p, gain=1)
                elif 'bias' in name:
                    nn.init.constant_(p, 0)

    def forward(self, encoder_inputs, pool, actions_old, n_steps, batch_size, greedy=False, _action=False):
        _input = encoder_inputs.new_zeros((encoder_inputs.size(0), encoder_inputs.size(2)))
        mask = encoder_inputs.new_zeros((encoder_inputs.size(0), encoder_inputs.size(1)))

        if _action:
            actions_old = actions_old.reshape(batch_size, n_nodes)
            # log_ps = []
            # actions = []
            entropys = []
            old_actions_probs = []
            # h0 = self.h0.unsqueeze(0).expand(encoder_inputs.size(0), -1)
            first_cat = self._input[None, :].expand(encoder_inputs.size(0), -1)

            for i in range(n_steps):
                if i == 0:
                    _input_first = first_cat

                else:
                    _input_first = torch.cat([first_node, _input], dim=-1)

                # -----------------------------------------------------------------------------pool+cat(first_node,current_node)
                _input_first = self.fc(_input_first)
                pool = self.fc1(pool)
                decoder_input = _input_first + pool
                # -----------------------------------------------------------------------------cat(pool,first_node,current_node)

                # decoder_input = torch.cat([pool,_input_first], dim=-1)
                # decoder_input  = self.fc(decoder_input)
                # -----------------------------------------------------------------------------------------------------------
                p = self.prob(decoder_input, encoder_inputs, mask)

                dist = Categorical(p)

                old_actions_prob = dist.log_prob(actions_old[:, i])

                entropy = dist.entropy()
                entropys.append(entropy.unsqueeze(1))
                old_actions_probs.append(old_actions_prob.unsqueeze(1))

                mask = mask.scatter(1, actions_old[:, i].unsqueeze(-1).expand(mask.size(0), -1), 1)
                _input = torch.gather(encoder_inputs, 1,
                                      actions_old[:, i].unsqueeze(-1).unsqueeze(-1).expand(encoder_inputs.size(0), -1,
                                                                                           encoder_inputs.size(
                                                                                               2))).squeeze(1)

                if i == 0:
                    first_node = _input

            # log_ps = torch.cat(log_ps,dim=1)
            # actions = torch.cat(actions,dim=1)
            entropys = torch.cat(entropys, dim=1)
            old_actions_probs = torch.cat(old_actions_probs, dim=1)
            # log_p = log_ps.sum(dim=1)
            entropy = entropys.mean(dim=1)
            old_actions_probs = old_actions_probs.sum(dim=1)

            return 0, 0, entropy, old_actions_probs
        else:
            log_ps = []
            actions = []
            # entropys = []
            # h0 = self.h0.unsqueeze(0).expand(encoder_inputs.size(0), -1)
            first_cat = self._input[None, :].expand(encoder_inputs.size(0), -1)
            for i in range(n_steps):
                if i == 0:
                    _input_first = first_cat

                else:
                    _input_first = torch.cat([first_node, _input], dim=-1)

                # -----------------------------------------------------------------------------pool+cat(first_node,current_node)
                _input_first = self.fc(_input_first)
                pool = self.fc1(pool)
                decoder_input = _input_first + pool
                # -----------------------------------------------------------------------------cat(pool,first_node,current_node)

                # decoder_input = torch.cat([pool,_input_first], dim=-1)
                # decoder_input  = self.fc(decoder_input)
                # -----------------------------------------------------------------------------------------------------------
                p = self.prob(decoder_input, encoder_inputs, mask)

                dist = Categorical(p)
                entropy = dist.entropy()

                if greedy:
                    _, index = p.max(dim=-1)
                else:
                    index = dist.sample()

                actions.append(index.data.unsqueeze(1))
                log_p = dist.log_prob(index)
                log_ps.append(log_p.unsqueeze(1))
                # entropys.append(entropy.unsqueeze(1))

                mask = mask.scatter(1, index.unsqueeze(-1).expand(mask.size(0), -1), 1)
                _input = torch.gather(encoder_inputs, 1,
                                      index.unsqueeze(-1).unsqueeze(-1).expand(encoder_inputs.size(0), -1,
                                                                               encoder_inputs.size(2))).squeeze(1)
                if i == 0:
                    first_node = _input

            log_ps = torch.cat(log_ps, dim=1)
            actions = torch.cat(actions, dim=1)
            # entropys = torch.cat(entropys, dim=1)

            log_p = log_ps.sum(dim=1)
            # entropy = entropys.mean(dim=1)

            return actions, log_p, 0, 0


class Model(nn.Module):  # Model 类结合了 Encoder 和 Decoder1，实现了完整的图神经网络结构，编码器负责提取图结构信息，解码器负责根据当前状态做决策。
    def __init__(self, input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_laysers):
        super(Model, self).__init__()
        self.encoder = Encoder(input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_laysers)
        self.decoder = Decoder1(hidden_node_dim, hidden_node_dim)

    def forward(self, datas, actions_old, n_steps, batch_size, greedy, _action):
        x = self.encoder(datas)  # (batch,seq_len,hidden_node_dim)
        pooled = x.mean(dim=1)
        actions, log_p, entropy, dists = self.decoder(x, pooled, actions_old, n_steps, batch_size, greedy, _action)

        return actions, log_p, entropy, dists, x


class Critic(nn.Module):  # 评估给定状态的价值

    def __init__(self, hidden_node_dim):
        super(Critic, self).__init__()

        self.fc1 = nn.Conv1d(hidden_node_dim, 20, kernel_size=1)
        self.fc2 = nn.Conv1d(20, 20, kernel_size=1)
        self.fc3 = nn.Conv1d(20, 1, kernel_size=1)

    def forward(self, x):
        x1 = x.transpose(2, 1)
        output = F.relu(self.fc1(x1))
        output = F.relu(self.fc2(output))
        value = self.fc3(output).sum(dim=2).squeeze(-1)
        return value


class Actor_critic(nn.Module):  # act 方法：根据输入数据生成动作和对应的概率。evaluate 方法：评估当前状态的价值并计算对应的策略（动作概率）和价值损失。
    def __init__(self, input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_laysers):
        super(Actor_critic, self).__init__()
        self.actor = Model(input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_laysers)
        self.critic = Critic(hidden_node_dim)

    def act(self, datas, actions, steps, batch_size, greedy, _action):
        actions, log_p, _, _, _ = self.actor(datas, actions, steps, batch_size, greedy, _action)

        return actions, log_p

    def evaluate(self, datas, actions, steps, batch_size, greedy, _action):
        _, _, entropy, old_log_p, x = self.actor(datas, actions, steps, batch_size, greedy, _action)

        value = self.critic(x)

        return entropy, old_log_p, value


class Memory:
    def __init__(self):
        self.input_x = []
        # self.input_index = []
        self.input_attr = []
        self.actions = []
        self.rewards = []
        self.log_probs = []

    def def_memory(self):
        self.input_x.clear()
        # self.input_index.clear()
        self.input_attr.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()


class Agentppo:
    def __init__(self, steps, greedy, lr, input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, epoch=1,
                 batch_size=32, conv_laysers=3, entropy_value=0.2, eps_clip=0.2):
        self.policy = Actor_critic(input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim, conv_laysers)
        self.old_polic = Actor_critic(input_node_dim, hidden_node_dim, input_edge_dim, hidden_edge_dim,
                                      conv_laysers)

        self.old_polic.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.MseLoss = nn.MSELoss()
        self.batch_size = batch_size
        self.epoch = epoch
        self.steps = steps
        self.entropy_value = entropy_value
        self.eps_clip = eps_clip
        self.greedy = greedy
        self._action = True
        self.conv_layers = conv_laysers
        self.input_node_dim = input_node_dim
        self.input_edge_dim = input_edge_dim
        self.hidden_node_dim = hidden_node_dim
        self.hidden_edge_dim = hidden_edge_dim

        self.times, self.losses, self.rewards, self.critic_rewards = [], [], [], []

    def adv_normalize(self, adv):
        std = adv.std()
        assert std != 0. and not torch.isnan(std), 'Need nonzero std'
        n_advs = (adv - adv.mean()) / (adv.std() + 1e-8)
        return n_advs

    def value_loss_gae(self, val_targ, old_vs, value_od, clip_val):
        vs_clipped = old_vs + torch.clamp(old_vs - value_od, -clip_val, +clip_val)
        val_loss_mat_unclipped = self.MseLoss(old_vs, val_targ)
        val_loss_mat_clipped = self.MseLoss(vs_clipped, val_targ)
        val_loss_mat = torch.max(val_loss_mat_unclipped, val_loss_mat_clipped)
        mse = val_loss_mat
        return mse

    def update(self, memory, epoch):
        old_input_x = torch.stack(memory.input_x)
        old_input_attr = torch.stack(memory.input_attr)
        old_action = torch.stack(memory.actions)
        old_rewards = torch.stack(memory.rewards).unsqueeze(-1)
        old_log_probs = torch.stack(memory.log_probs).unsqueeze(-1)

        datas = []
        edges_index = []
        for i in range(n_nodes):
            for j in range(n_nodes):
                edges_index.append([i, j])
        edges_index = torch.LongTensor(edges_index)
        edges_index = edges_index.transpose(dim0=0, dim1=1)
        for i in range(old_input_x.size(0)):
            data = Data(
                x=old_input_x[i],
                edge_index=edges_index,
                edge_attr=old_input_attr[i],
                actions=old_action[i],
                rewards=old_rewards[i],
                log_probs=old_log_probs[i]
            )
            datas.append(data)
        self.policy.to(device)
        data_loader = DataLoader(datas, batch_size=self.batch_size, shuffle=False)
        # 学习率退火
        scheduler = LambdaLR(self.optimizer, lr_lambda=lambda f: 0.96 ** epoch)

        for i in range(self.epoch):

            self.policy.train()
            epoch_start = time.time()
            start = epoch_start
            self.times, self.losses, self.rewards, self.critic_rewards = [], [], [], []

            for batch_idx, batch in enumerate(data_loader):
                batch = batch.to(device)
                entropy, log_probs, value = self.policy.evaluate(batch, batch.actions, self.steps, self.batch_size,
                                                                 self.greedy, self._action)
                # advangtage function

                #base_reward = self.adv_normalize(base_reward)
                rewar = batch.rewards
                rewar = self.adv_normalize(rewar)
                # Value function clipping
                mse_loss = self.MseLoss(rewar, value)

                ratios = torch.exp(log_probs - batch.log_probs)

                # norm advantages
                advantages = rewar - value.detach()
                # advantages = self.adv_normalize(advantages)
                # PPO loss

                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                # total loss

                loss = torch.min(surr1, surr2) + 0.5 * mse_loss - self.entropy_value * entropy
                self.optimizer.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_grad_norm)
                self.optimizer.step()

                scheduler.step()

        self.old_polic.load_state_dict(self.policy.state_dict())


if __name__ == '__main__':
    att = Attention1()
    print(att)

