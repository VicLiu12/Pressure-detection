import torch
import torch.nn as nn
import torch.nn.functional as F

class Cost_Focal_Loss(nn.Module):
    
    def __init__(self, alpha = 1.0, gamma = 2.0, l2_reg = 0.1):
        super(Cost_Focal_Loss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.l2_reg = l2_reg


        #Cost Sensitive Learning & Prior Matrix
        #橫排:真實類別  直排:預測類別
        #[Invalid, SDTI, Stage_I, Stage_II, Stage_III, Stage_IV, Unstageable]
        prior_matrix = [
            [1.0, 5.0, 2.0, 3.0, 4.0, 5.0, 5.0], #Invalid
            [6.0, 1.0, 5.0, 4.0, 2.0, 2.0, 2.0], #SDTI
            [2.0, 3.0, 1.0, 1.5, 3.0, 5.0, 4.0], #Stage_I
            [4.0, 2.0, 4.0, 1.0, 1.5, 3.0, 3.0], #Stage_II
            [6.0, 2.0, 5.0, 3.0, 1.0, 1.5, 1.5], #Stage_III
            [8.0, 2.0, 6.0, 5.0, 4.5, 1.0, 1.5], #Stage_IV
            [8.0, 2.0, 6.0, 5.0, 1.5, 1.5, 1.0]  #Unstageble
        ]

        #將Prior Matrix作為固定參考，不會餐與梯度更新
        self.register_buffer("prior_matrix", torch.tensor(prior_matrix, dtype = torch.float32))

        #將同樣的矩陣設為dynamic matrix，代表這個矩陣可以隨著神經網路一起被訓練以及微調
        self.dynamic_matrix = nn.Parameter(torch.tensor(prior_matrix, dtype = torch.float32))
        

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction = 'none')
        #Focal Loss焦點損失函數
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        probs = F.softmax(inputs, dim = 1)
        
        targets_costs = self.dynamic_matrix[targets]

        #Expected Costs期望代價 --> 期望值的概念
        expected_costs = torch.sum(probs * targets_costs, dim = 1)
        
        weighted_loss = focal_loss * expected_costs
        final_loss = weighted_loss.mean()

        #L2正規畫 (L2 Regularization / Weight Decy) --> 避免dynamic matrix出現極端狀況
        reg_loss = self.l2_reg * torch.norm(self.dynamic_matrix - self.prior_matrix)
        
        return final_loss + reg_loss
    
class OrdinalSupConLoss(nn.Module):
    def __init__(self, temperature = 0.07):
        super(OrdinalSupConLoss, self).__init__()
        self.temperature = temperature
        
        #不同分類的相互推開的力度
        #[Ivalid, SDTI, StageI, StageII, StageIII, StageIV, Unstageable]
        ordinal_levels = [0.0, 4.5, 1.0, 2.0, 3.0, 5.0, 4.0]
        self.register_buffer("ordinal_levels", torch.tensor(ordinal_levels, dtype = torch.float32))
        
    def forward(self, feature, labels):
        #feature : 來自 projection_head 且已 L2 Normalize 的特徵
        device = feature.device
        batch_size = feature.shape[0]
        
        #計算Batch中樣本間的相似度距離
        sim_matrix = torch.matmul(feature, feature.T) / self.temperature
        
        sim_matrix_max, _ = torch.max(sim_matrix, dim = 1, keepdim = True)
        logits = sim_matrix - sim_matrix_max.detach()
        
        #同類別的樣本位置設為 1
        labels_col = labels.view(-1, 1)
        mask = torch.eq(labels_col, labels_col.T).float().to(device)
        
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size, device = device).view(-1, 1),
            0
        )
        mask = mask * logits_mask
        
        #計畫Batch內的階層距離，距離越遠則給予越大的排斥利
        sample_levels = self.ordinal_levels[labels.view(-1)]
        level_diff = torch.abs(sample_levels.view(-1, 1) - sample_levels.view(1, -1))
        distance_weight = torch.ones_like(level_diff) + (1.0 - mask) * level_diff
        
        #設定帶有加權的Log-Softmax
        exp_logits = torch.exp(logits) * logits_mask * distance_weight
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim = True) + 1e-12)
        
        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)
        
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum
        
        loss = -mean_log_prob_pos.mean()
        return loss


class UnimodalRegressionLoss(nn.Module):
    def __init__(self, only_stages_1_to_4 = False):
        super(UnimodalRegressionLoss, self).__init__()
        self.only_stages_1_to_4 = only_stages_1_to_4

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim = 1)
        device = probs.device

        if self.only_stages_1_to_4:
            #僅對Stage 1~Stage 4進行單峰分布
            valid_mask = (targets >= 2) & (targets <= 5)
            if not valid_mask.any():
                return logits.sum() * 0.0

            probs = probs[valid_mask][:, 2:6]
            targets = targets[valid_mask] - 2

        batch_size, num_classes = probs.shape

        #計算相鄰類別機率的插植
        diff = probs[:, 1:] - probs[:, :-1]

        idx = torch.arange(num_classes, device = device).unsqueeze(0).expand(batch_size, -1)
        true_class = targets.unsqueeze(1)

        #左側->機率遞增 
        left_mask = (idx[:, 1:] <= true_class).float()
        left_penalty = F.relu(-diff) * left_mask

        #右側->機率遞檢
        right_mask = (idx[:, :-1] >= true_class).float()
        right_penalty = F.relu(diff) * right_mask

        loss = (left_penalty + right_penalty).sum(dim=1).mean()
        return loss
    

        
class JoinLoss(nn.Module):
    def __init__(self, alpha = 1.0, gamma = 2.0, l2_reg = 0.1, lambda_con = 1.0, temperature = 0.07, lambda_uni = 3.0, only_stages_1_to_4 = False):
        super(JoinLoss, self).__init__()
        self.cls_loss_fn = Cost_Focal_Loss(alpha = alpha, gamma=gamma, l2_reg = l2_reg)
        self.con_loss_fn = OrdinalSupConLoss(temperature=temperature)
        self.uni_loss_fn = UnimodalRegressionLoss(only_stages_1_to_4 = only_stages_1_to_4)

        self.lambda_con = lambda_con
        self.lambda_uni = lambda_uni
        
    def forward(self, classification_result, projected_feature, targets):
        with torch.amp.autocast(device_type = classification_result.device.type, enabled = False):
            classification_result = classification_result.float()
            projected_feature = projected_feature.float()

            cls_loss = self.cls_loss_fn(classification_result, targets)

            con_loss = self.con_loss_fn(projected_feature, targets)

            uni_loss = self.uni_loss_fn(classification_result, targets)

            total_loss = cls_loss + (self.lambda_con * con_loss) + (self.lambda_uni * uni_loss)
        
        return total_loss, cls_loss, con_loss, uni_loss




if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    batch_size = 8
    num_classes = 7
    latent_dim =128
        
    mock_class_out = torch.randn(batch_size, num_classes,requires_grad = True).to(device)
    mock_proj_out = F.normalize(torch.randn(batch_size, latent_dim, requires_grad = True), p = 2, dim=1).to(device)
    mock_targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 3], device = device) 
    
    for mode in [False, True]:
        criterion = JoinLoss(alpha=1.0, lambda_con=1.0, lambda_uni=3.0, only_stages_1_to_4=mode).to(device)
        total_loss, cls_loss, con_loss, uni_loss = criterion(mock_class_out, mock_proj_out, mock_targets)
        print(f"[only_stages_1_to_4={mode}] Total: {total_loss.item():.4f} | Cls: {cls_loss.item():.4f} | Con: {con_loss.item():.4f} | Uni: {uni_loss.item():.4f}")
        

