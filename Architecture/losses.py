import torch
import torch.nn as nn
import torch.nn.functional as F

class BPRRankingLoss(nn.Module):
    """
    Bayesian Personalized Ranking (BPR) Criterion (Section 3.6, Eq. 24).
    L_BPR = - sum log(sigmoid(y_pos - y_neg))
    """
    def __init__(self):
        super().__init__()

    def forward(self, pos_scores, neg_scores):
        diff = pos_scores - neg_scores
        loss = -torch.mean(F.logsigmoid(diff))
        return loss


class ContrastiveSimilarityLoss(nn.Module):
    """
    Contrastive Similarity Loss (Section 3.6, Eq. 25).
    Draws semantically consistent user-item embeddings closer while pushing apart negative items.
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, user_emb, pos_item_emb, neg_item_emb):
        # Normalize representations to unit sphere
        u_norm = F.normalize(user_emb, p=2, dim=-1)
        p_norm = F.normalize(pos_item_emb, p=2, dim=-1)
        n_norm = F.normalize(neg_item_emb, p=2, dim=-1)

        sim_pos = torch.sum(u_norm * p_norm, dim=-1) / self.temperature
        sim_neg = torch.sum(u_norm * n_norm, dim=-1) / self.temperature

        # InfoNCE style contrastive loss between positive and negative pair
        logits = torch.stack([sim_pos, sim_neg], dim=1) # [B, 2]
        labels = torch.zeros(user_emb.size(0), dtype=torch.long, device=user_emb.device)
        loss = F.cross_entropy(logits, labels)
        return loss


class ContextualRegularizationLoss(nn.Module):
    """
    Contextual Regularization Loss (Section 3.6, Eq. 26).
    L_reg = mean( || y(u, i, c) - y(u, i, c') ||^2 )
    Penalizes drastic prediction shifts under small contextual perturbations.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pos_scores, pos_scores_perturbed):
        loss = F.mse_loss(pos_scores, pos_scores_perturbed)
        return loss


class CATSARCompositeLoss(nn.Module):
    """
    Unified composite objective function (Section 3.6, Eq. 27).
    L_total = L_BPR + lambda_1 * L_contrastive + lambda_2 * L_contextual_reg
    """
    def __init__(self, lambda_1=0.2, lambda_2=0.1, temperature=0.1):
        super().__init__()
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.bpr_loss = BPRRankingLoss()
        self.contrastive_loss = ContrastiveSimilarityLoss(temperature=temperature)
        self.context_reg_loss = ContextualRegularizationLoss()

    def forward(self, output_dict):
        pos_scores = output_dict["pos_scores"]
        neg_scores = output_dict["neg_scores"]
        pos_scores_perturbed = output_dict["pos_scores_perturbed"]
        user_emb = output_dict["U_user"]
        pos_item_emb = output_dict["S_pos"]
        neg_item_emb = output_dict["S_neg"]

        l_bpr = self.bpr_loss(pos_scores, neg_scores)
        l_con = self.contrastive_loss(user_emb, pos_item_emb, neg_item_emb)
        l_reg = self.context_reg_loss(pos_scores, pos_scores_perturbed)

        l_total = l_bpr + self.lambda_1 * l_con + self.lambda_2 * l_reg

        return {
            "loss": l_total,
            "bpr_loss": l_bpr.item(),
            "contrastive_loss": l_con.item(),
            "context_reg_loss": l_reg.item(),
        }
