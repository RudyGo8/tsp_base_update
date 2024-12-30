# # -*- coding: utf-8 -*-
# # __author:"Robot"
# # @time:2024/12/28 20:33
#
# """""""以下为图卷积模块"""""""
#
#
# def conv_init(conv):
#     if conv.weight is not None:
#         nn.init.kaiming_normal_(conv.weight, mode='fan_out')
#     if conv.bias is not None:
#         nn.init.constant_(conv.bias, 0)
#
#
# class CTRGC(nn.Module):
#     def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1):
#         super(CTRGC, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         if in_channels == 3 or in_channels == 9:
#             self.rel_channels = 8
#             self.mid_channels = 16
#         else:
#             self.rel_channels = in_channels // rel_reduction
#             self.mid_channels = in_channels // mid_reduction
#         self.conv1 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
#         self.conv2 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
#         self.conv3 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
#         self.conv4 = nn.Conv2d(self.rel_channels, self.out_channels, kernel_size=1)
#         self.tanh = nn.Tanh()
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 conv_init(m)
#             elif isinstance(m, nn.BatchNorm2d):
#                 bn_init(m, 1)
#
#     def forward(self, x, A=None, alpha=1):
#         x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
#         x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))
#         x1 = self.conv4(x1) * alpha + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)  # N,C,V,V
#         x1 = torch.einsum('ncuv,nctv->nctu', x1, x3)
#         # print(x1.shape)
#         return x1
#
#
#
# '''#'''
# self.ctr = CTRGC(128,128)
#
# print(x.shape)
#         B, C = x.size()
#         print(B, C)
#         H, W = 1, 1
#         x_reshape = x.view(-1, 128, H, W)
#         print(x_reshape.shape)
#         x = self.ctr(x_reshape)
#         print(x.shape)
#
#         B, C, H, W = x.size()
#         x = x.view(B, C)
#         print(x.shape)  # 10240, 128
#         x = x.reshape((batch_size, -1, self.hidden_node_dim))
