import torch
import torch.nn as nn
import torch.nn.functional as F
from GAT import GATv2Conv
from utils import train_features_choose, test_features_choose, build_heterograph
from pytorch_metric_learning import losses
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module): # HGCNet
    def __init__(self, embedding_size, drop_rate):
        super(MLP, self).__init__()
        self.embedding_size = embedding_size
        self.drop_rate = drop_rate
        def init_weights(m):
            if type(m) == nn.Linear:
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif type(m) == nn.Conv2d:
                nn.init.kaiming_normal_(m.weight)

        self.mlp_prediction = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size // 2),
            nn.GELU(),
            nn.Dropout(self.drop_rate),
            nn.Linear(self.embedding_size // 2, self.embedding_size // 4),
            nn.GELU(),
            nn.Dropout(self.drop_rate),
            nn.Linear(self.embedding_size // 4, self.embedding_size // 6),
            nn.GELU(),
            nn.Dropout(self.drop_rate),
            nn.Linear(self.embedding_size // 6, 1, bias=False),
            nn.Sigmoid()
        ).to(device)
        self.mlp_prediction.apply(init_weights)

    def forward(self, rd_features_embedding):
        predict_result = self.mlp_prediction(rd_features_embedding)
        # print('/////',rd_features_embedding.shape)
        return predict_result
        # model = HGCNet(298, 33, 256, 16, 0.2, 7386, 1).to(device)
class HGCNet(nn.Module):  #HGCNet
    def __init__(self, in_circfeat_size, in_disfeat_size, outfeature_size, heads, drop_rate,
                 features_embedding_size, negative_times):
        super(HGCNet, self).__init__()
        self.in_circfeat_size = in_circfeat_size#625
        self.in_disfeat_size = in_disfeat_size#93
        self.outfeature_size = outfeature_size#64 128 192 256 320 
        self.heads = heads#4 8 12 16 20 
        self.drop_rate = drop_rate#0.1
        self.features_embedding_size = features_embedding_size#2778
        self.negative_times = negative_times#1
        self.gelu = nn.GELU()
        self.sigmoid = nn.Sigmoid()        
 
        # 图注意层（多头）
        self.att_layer = GATv2Conv(self.outfeature_size, self.outfeature_size, self.heads, self.drop_rate,
                                   self.drop_rate)
        # 定义投影算子
        self.W_rna = nn.Parameter(torch.zeros(size=(self.in_circfeat_size, self.outfeature_size)))
        self.W_dis = nn.Parameter(torch.zeros(size=(self.in_disfeat_size, self.outfeature_size)))
        # 初始化投影算子
        nn.init.kaiming_normal_(self.W_rna.data)
        nn.init.kaiming_normal_(self.W_dis.data)
        def init_weights(m):
            if type(m) == nn.Linear:
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif type(m) == nn.Conv2d:
                nn.init.kaiming_normal_(m.weight)
        # 二维卷积层搭建
        self.cnn_layer4a = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads, 4), padding=1),
            nn.GELU(),
            nn.Flatten()
        ).to(device)
        self.cnn_layer4b = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads, 4), padding=1),
            nn.GELU(),
            nn.Flatten()
        ).to(device)

        self.cnn_layer16a = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads, 16), padding=0),
            nn.GELU(),
            nn.Flatten()
        ).to(device)
        self.cnn_layer16b = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads, 16), padding=0),
            nn.GELU(),
            nn.Flatten()
        ).to(device)

        self.cnn_layer32a = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads, 32), padding=0),
            nn.GELU(),
            nn.Flatten()
        ).to(device)
        self.cnn_layer32b = nn.Sequential(
            nn.Conv2d(1, 6, (self.heads,32), padding=0),
            nn.GELU(),
            nn.Flatten()
        ).to(device)

        # 初始化
        self.cnn_layer4a.apply(init_weights)
        self.cnn_layer16a.apply(init_weights)
        self.cnn_layer32a.apply(init_weights)
        self.cnn_layer4b.apply(init_weights)
        self.cnn_layer16b.apply(init_weights)
        self.cnn_layer32b.apply(init_weights)
        # MLP
        self.mlp_prediction = MLP(self.features_embedding_size, self.drop_rate)

    def forward(self, graph, circ_feature_tensor, dis_feature_tensor, rel_matrix, train_model):
        circ_circ_f = circ_feature_tensor.mm(self.W_rna)
        # print('circ_circ_f',circ_circ_f.shape)
        dis_dis_f = dis_feature_tensor.mm(self.W_dis)
        # print('dis_dis_f',dis_dis_f.shape)
        N = circ_circ_f.size()[0] + dis_dis_f.size()[0]  # 异构网络的节点个数,num_circ+num_dis
        # print('N',N)
        # 异构网络节点的特征表达矩阵
        h_c_d_feature = torch.cat((circ_circ_f, dis_dis_f), dim=0)
        # print('h_c_d_feature',h_c_d_feature.shape)
        # 特征聚合
        dgam = self.att_layer(graph, h_c_d_feature)  # size:[nodes,heads,outfeature_size]
      
        x = dgam.view(N, 1, self.heads, -1)        
        cnn_embedding4a = self.gelu(self.cnn_layer4a(x).view(N, -1))
        cnn_embedding4b = self.sigmoid(self.cnn_layer4b(x).view(N, -1))
        cnn_embedding4 = cnn_embedding4a*cnn_embedding4b
        # print('cnn_embedding4',cnn_embedding4.shape)

        cnn_embedding16a = self.gelu(self.cnn_layer16a(x).view(N, -1))
        cnn_embedding16b = self.sigmoid(self.cnn_layer16b(x).view(N, -1))
        cnn_embedding16 = cnn_embedding16a*cnn_embedding16b
        # print('cnn_embedding16',cnn_embedding16.shape)
        cnn_embedding32a = self.gelu(self.cnn_layer32b(x).view(N, -1))
        cnn_embedding32b = self.sigmoid(self.cnn_layer32b(x).view(N, -1))
        cnn_embedding32 = cnn_embedding32a*cnn_embedding32b
        # print('cnn_embedding32',cnn_embedding32.shape)

        dgcm_outputs = torch.cat([cnn_embedding4, cnn_embedding16, cnn_embedding32], dim=1)

        if train_model:
            train_features_inputs, train_lable,features_embedding_rna,features_embedding_dis = train_features_choose(rel_matrix, dgcm_outputs, self.negative_times)
            train_mlp_result = self.mlp_prediction(train_features_inputs)

            return train_mlp_result, train_lable, features_embedding_rna,features_embedding_dis
        else:
            test_features_inputs, test_lable,features_embedding_rna,features_embedding_dis = test_features_choose(rel_matrix, dgcm_outputs)
            test_mlp_result = self.mlp_prediction(test_features_inputs)
            return test_mlp_result, test_lable,features_embedding_rna,features_embedding_dis
