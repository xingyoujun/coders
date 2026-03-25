import torch
import torch.nn as nn
from mmdet.models.builder import LOSSES

@LOSSES.register_module()
class Rot3dLoss(nn.Module):
    def __init__(self,  loss_weight=1.0):
        super(Rot3dLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = 'mean'

    def forward(self, inputs, targets, avg_factor):
        """Forward function to calculate accuracy.

        Args:
            pred (torch.Tensor): Prediction of models.
            target (torch.Tensor): Target for each prediction.

        Returns:
            tuple[float]: The accuracies under different topk criterions.
        """  

        if targets.numel() == 0:
            return inputs.sum() * 0

        assert inputs.size() == targets.size()
    
        p_x = inputs[:,0:3].view(-1, 3, 1)
        p_y = inputs[:,3:6].view(-1, 3, 1)
        p_z = inputs[:,6:9].view(-1, 3, 1)
        p_matrix = torch.cat((p_x, p_y, p_z), 2) #n_q,3,3

        g_x = targets[:,0:3].view(-1, 3, 1)
        g_y = targets[:,3:6].view(-1, 3, 1)
        g_z = targets[:,6:9].view(-1, 3, 1)
        g_matrix = torch.cat((g_x, g_y, g_z), 2) #n_q,3,3
        
        m = torch.bmm(p_matrix, g_matrix.transpose(1, 2))  # b*3*3
        m_trace = torch.einsum("bii->b", m)  # batch trace

        cos = (m_trace - 1) / 2  # [-1, 1]
        eps = 1e-6
        cos = torch.clamp(cos, -1+eps, 1-eps)  # avoid nan
    
        dist = (1 - cos) / 2  # [0, 1]
        
        if self.reduction == "mean":
            loss = dist.sum() / avg_factor
        elif self.reduction == "sum":
            loss = dist.sum()
        else:
            loss = dist
    
        return self.loss_weight * loss