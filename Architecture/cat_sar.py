import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DisambiguationAttentionModule(nn.Module):
    """
    DAM: Disambiguation Attention Module (Section 3.3, Eq. 3-5).
    Calculates pairwise semantic similarity S_ij between item representations,
    aggregates semantic influence, and dynamically fuses using learnable weight beta.
    """
    def __init__(self, embedding_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.scale = 1.0 / math.sqrt(embedding_dim)
        self.beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.key_proj = nn.Linear(embedding_dim, embedding_dim)
        self.val_proj = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H):
        """
        Args:
            H: [batch_size, seq_len, dim] or [batch_size, dim]
        Returns:
            S_star: Disambiguated item representation
            attn_weights: Pairwise disambiguation attention weights
        """
        is_2d = False
        if H.dim() == 2:
            is_2d = True
            H = H.unsqueeze(1) # [B, 1, D]

        Q = self.query_proj(H) # [B, L, D]
        K = self.key_proj(H)   # [B, L, D]
        V = self.val_proj(H)   # [B, L, D]

        # Scaled dot-product pairwise similarity S_ij (Eq. 3)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Aggregated semantic influence H_tilde (Eq. 4)
        H_tilde = torch.matmul(attn_weights, V)

        # Dynamic balancing with learnable beta (Eq. 5)
        beta_clamped = torch.sigmoid(self.beta)
        S_star = (1.0 - beta_clamped) * H + beta_clamped * H_tilde

        if is_2d:
            S_star = S_star.squeeze(1)
            attn_weights = attn_weights.squeeze(1)

        return S_star, attn_weights


class SemanticFlow(nn.Module):
    """
    Semantic Flow: Semantic Encoding Block (Section 3.3).
    Encodes raw metadata tokens/TF-IDF SVD features, processes through multi-head self-attention,
    and disambiguates item representations via DAM.
    """
    def __init__(self, num_items, embedding_dim=64, pretrained_semantic=None, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_items = num_items
        self.embedding_dim = embedding_dim

        # Item ID embedding + Pretrained TF-IDF/SVD semantic matrix
        self.item_id_embed = nn.Embedding(num_items, embedding_dim, padding_idx=0)
        
        if pretrained_semantic is not None:
            self.semantic_embed = nn.Embedding.from_pretrained(
                torch.tensor(pretrained_semantic, dtype=torch.float32),
                freeze=False,
                padding_idx=0
            )
        else:
            self.semantic_embed = nn.Embedding(num_items, embedding_dim, padding_idx=0)

        self.input_proj = nn.Linear(embedding_dim * 2, embedding_dim)

        # Multi-head self-attention encoder (Eq. 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.wo = nn.Linear(embedding_dim, embedding_dim)

        # DAM (Eq. 3-5)
        self.dam = DisambiguationAttentionModule(embedding_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, item_ids):
        """
        Args:
            item_ids: [batch_size] or [batch_size, seq_len]
        Returns:
            S_star: Disambiguated semantic embeddings
            dam_attn: Attention weights for interpretability
        """
        id_emb = self.item_id_embed(item_ids)
        sem_emb = self.semantic_embed(item_ids)
        E0 = self.input_proj(torch.cat([id_emb, sem_emb], dim=-1)) # [B, D] or [B, L, D]

        is_1d = (item_ids.dim() == 1)
        if is_1d:
            E0 = E0.unsqueeze(1) # [B, 1, D]

        H = self.transformer_encoder(E0)
        H = self.wo(H)

        S_star, dam_attn = self.dam(H)

        if is_1d:
            S_star = S_star.squeeze(1)
            dam_attn = dam_attn.squeeze(1)

        return S_star, dam_attn


class ContextFusionTransformer(nn.Module):
    """
    CFT: Context Fusion Transformer (Section 3.4, Eq. 8-11).
    Fuses user behavioural sequence and real-time contextual conditions using
    multi-head attention and an adaptive gating mechanism gamma.
    """
    def __init__(self, embedding_dim=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.wu = nn.Linear(embedding_dim, embedding_dim)

        # Adaptive gating parameter gamma (Eq. 11)
        self.gamma = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout)

    def forward(self, B_u, C_u0):
        """
        Args:
            B_u: Behavioural embedding [batch_size, seq_len, dim] or [batch_size, dim]
            C_u0: Initial contextual embedding [batch_size, dim]
        Returns:
            C_u_star: Contextualized user embedding
            cft_attn: Attention weights
        """
        if B_u.dim() == 2:
            B_u = B_u.unsqueeze(1) # [B, 1, D]
        
        C_ctx = C_u0.unsqueeze(1) # [B, 1, D]

        B, L_b, D = B_u.shape
        _, L_c, _ = C_ctx.shape

        # Query from B_u, Key and Value from C_u0
        Q = self.q_proj(B_u).view(B, L_b, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(C_ctx).view(B, L_c, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(C_ctx).view(B, L_c, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Head outputs
        O = torch.matmul(attn, V) # [B, heads, L_b, head_dim]
        O = O.transpose(1, 2).contiguous().view(B, L_b, D)

        # Linear projection U_u (Eq. 10)
        U_u = self.wu(O)

        # Pool over sequence length if needed
        B_pooled = B_u.mean(dim=1)
        U_pooled = U_u.mean(dim=1)

        # Adaptive gating mechanism (Eq. 11)
        gamma_clamped = torch.sigmoid(self.gamma)
        C_u_star = gamma_clamped * U_pooled + (1.0 - gamma_clamped) * B_pooled

        return C_u_star, attn.mean(dim=1)


class ContextualFlow(nn.Module):
    """
    Contextual Flow: Contextual Encoding Block (Section 3.4).
    Embeds situational context (device, time-of-day), models behavioural sequence,
    and applies Context Fusion Transformer (CFT).
    """
    def __init__(self, embedding_dim=64, num_devices=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Contextual signal embeddings (Eq. 6)
        self.device_embed = nn.Embedding(num_devices, embedding_dim // 2)
        self.temporal_proj = nn.Linear(2, embedding_dim // 2) # sine, cosine hour features
        self.context_proj = nn.Linear(embedding_dim, embedding_dim)

        # Behavioural sequence Transformer (Eq. 7)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.behaviour_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # CFT module (Eq. 8-11)
        self.cft = ContextFusionTransformer(embedding_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, item_embeddings, context_signals):
        """
        Args:
            item_embeddings: [batch_size, seq_len, dim]
            context_signals: [batch_size, 3] -> (device, hour_sin, hour_cos)
        Returns:
            C_u_star: Final contextualized user embedding
            cft_attn: Attention weights
            C_u0: Initial context embedding
        """
        device_idx = context_signals[:, 0].long().clamp(0, 3)
        time_feats = context_signals[:, 1:3]

        dev_emb = self.device_embed(device_idx)
        time_emb = self.temporal_proj(time_feats)
        C_u0 = self.context_proj(torch.cat([dev_emb, time_emb], dim=-1)) # Eq. 6

        # Behaviour sequence encoding (Eq. 7)
        B_u = self.behaviour_encoder(item_embeddings)

        # CFT fusion (Eq. 8-11)
        C_u_star, cft_attn = self.cft(B_u, C_u0)

        return C_u_star, cft_attn, C_u0


class CoAttentiveCorrelationLayer(nn.Module):
    """
    CoSeCo: Co-Attentive Correlation Layer (Section 3.5, Eq. 12-15).
    Enables bidirectional alignment between semantic (S_i*) and contextual (C_u*) spaces.
    """
    def __init__(self, embedding_dim=64, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.scale = 1.0 / math.sqrt(embedding_dim)

        # Item-to-context projections (Eq. 12-13)
        self.w_iu_q = nn.Linear(embedding_dim, embedding_dim)
        self.w_iu_k = nn.Linear(embedding_dim, embedding_dim)
        self.w_iu_v = nn.Linear(embedding_dim, embedding_dim)

        # Context-to-item projections (Eq. 14)
        self.w_ui_q = nn.Linear(embedding_dim, embedding_dim)
        self.w_ui_k = nn.Linear(embedding_dim, embedding_dim)
        self.w_ui_v = nn.Linear(embedding_dim, embedding_dim)

        # Fusion coefficient alpha (Eq. 15)
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout)

    def forward(self, S_star, C_u_star):
        """
        Args:
            S_star: Semantic embeddings [B, D]
            C_u_star: Contextual embeddings [B, D]
        Returns:
            Z_iu: Bidirectionally aligned embedding [B, D]
            A_iu, A_ui: Alignment attention matrices
        """
        S_exp = S_star.unsqueeze(1) # [B, 1, D]
        C_exp = C_u_star.unsqueeze(1) # [B, 1, D]

        # 1. Item-to-Context Attention (Eq. 12-13)
        Q_iu = self.w_iu_q(S_exp)
        K_iu = self.w_iu_k(C_exp)
        V_iu = self.w_iu_v(C_exp)
        scores_iu = torch.matmul(Q_iu, K_iu.transpose(-2, -1)) * self.scale
        A_iu = F.softmax(scores_iu, dim=-1)
        S_tilde = torch.matmul(A_iu, V_iu).squeeze(1)

        # 2. Context-to-Item Attention (Eq. 14)
        Q_ui = self.w_ui_q(C_exp)
        K_ui = self.w_ui_k(S_exp)
        V_ui = self.w_ui_v(S_exp)
        scores_ui = torch.matmul(Q_ui, K_ui.transpose(-2, -1)) * self.scale
        A_ui = F.softmax(scores_ui, dim=-1)
        C_tilde = torch.matmul(A_ui, V_ui).squeeze(1)

        # 3. Bidirectional Fusion (Eq. 15)
        alpha_clamped = torch.sigmoid(self.alpha)
        Z_iu = alpha_clamped * S_tilde + (1.0 - alpha_clamped) * C_tilde

        return Z_iu, A_iu.squeeze(1), A_ui.squeeze(1)


class TemporalDriftControlLayer(nn.Module):
    """
    TDC: Temporal Drift Control Layer (Section 3.5, Eq. 16-19).
    Models dynamic user preference drift via exponential time-decay,
    re-weights recent interactions, and stabilizes long-term patterns via tanh projection.
    """
    def __init__(self, embedding_dim=64):
        super().__init__()
        self.embedding_dim = embedding_dim
        # Learnable decay rate lambda_t (Eq. 16)
        self.decay_rate = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        
        # Stabilization non-linear projection (Eq. 18)
        self.w_r = nn.Linear(embedding_dim, embedding_dim)
        
        # Learnable temporal stability parameter mu (Eq. 19)
        self.mu = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, Z_iu, interaction_times, current_time):
        """
        Args:
            Z_iu: Fused embedding [B, D]
            interaction_times: [B, L] timestamps of past interactions
            current_time: [B] timestamp of current evaluation
        Returns:
            R_hat: Temporally stabilized user embedding [B, D]
        """
        # Time-decay coefficient w_iu(t) = exp(-lambda_t * |T - t|) (Eq. 16)
        # Normalize time difference to avoid numerical overflow
        if interaction_times.dim() == 2:
            last_times = interaction_times[:, -1]
        else:
            last_times = interaction_times
        
        time_diff = torch.abs(current_time - last_times) / 86400.0 # difference in days
        decay = torch.exp(-F.relu(self.decay_rate) * time_diff).unsqueeze(-1) # [B, 1]

        # Recency-weighted embedding R_u (Eq. 17)
        R_u = decay * Z_iu

        # Long-term trend stabilization via tanh (Eq. 18)
        R_tilde = torch.tanh(self.w_r(R_u))

        # Weighted fusion of short-term and long-term stability (Eq. 19)
        mu_clamped = torch.sigmoid(self.mu)
        R_hat = mu_clamped * R_tilde + (1.0 - mu_clamped) * R_u

        return R_hat


class MetaRelationalSemanticMappingLayer(nn.Module):
    """
    MRSM: Meta-Relational Semantic Mapping Layer (Section 3.5, Eq. 20-23).
    Transfers relational knowledge across latent clusters to overcome cold-start & sparsity.
    """
    def __init__(self, embedding_dim=64, num_clusters=16, temperature=0.2):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_clusters = num_clusters
        self.temperature = temperature

        # Learnable latent cluster centroids C_m (Eq. 20)
        self.clusters = nn.Parameter(torch.randn(num_clusters, embedding_dim))
        nn.init.orthogonal_(self.clusters)

    def forward(self, R_hat):
        """
        Args:
            R_hat: [B, D]
        Returns:
            R_prime: Meta-relational synthesized embedding [B, D]
            pi_um: Soft attention assignment to clusters [B, M]
        """
        # Normalized similarity between user representation and cluster centroids (Eq. 21)
        r_norm = F.normalize(R_hat, p=2, dim=-1)
        c_norm = F.normalize(self.clusters, p=2, dim=-1)
        sim_scores = torch.matmul(r_norm, c_norm.transpose(0, 1)) / self.temperature

        # Soft attention weights pi_um (Eq. 22)
        pi_um = F.softmax(sim_scores, dim=-1)

        # Relational knowledge synthesis R_prime (Eq. 23)
        R_prime = torch.matmul(pi_um, self.clusters)

        return R_prime, pi_um


class CAT_SAR(nn.Module):
    """
    Full CAT-SAR (Context-Aware Temporal Semantic Adaptive Recommendation) Framework.
    Integrates Semantic Flow, Contextual Flow, and Learning Flow (CoSeCo, TDC, MRSM).
    """
    def __init__(self, num_users, num_items, embedding_dim=64, pretrained_semantic=None,
                 num_clusters=16, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim

        # 1. Semantic Flow
        self.semantic_flow = SemanticFlow(
            num_items=num_items,
            embedding_dim=embedding_dim,
            pretrained_semantic=pretrained_semantic,
            num_heads=num_heads,
            dropout=dropout
        )

        # 2. Contextual Flow
        self.contextual_flow = ContextualFlow(
            embedding_dim=embedding_dim,
            num_devices=4,
            num_heads=num_heads,
            dropout=dropout
        )

        # 3. Learning Flow Modules
        self.coseco = CoAttentiveCorrelationLayer(embedding_dim=embedding_dim, dropout=dropout)
        self.tdc = TemporalDriftControlLayer(embedding_dim=embedding_dim)
        self.mrsm = MetaRelationalSemanticMappingLayer(embedding_dim=embedding_dim, num_clusters=num_clusters)

        # Final decoder / scoring
        self.score_mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1)
        )

    def encode_user(self, item_seq, context_signals, time_seq, current_time):
        """
        Encodes user representation through Contextual Flow and Learning Flow.
        """
        # Obtain disambiguated representations of past sequence items
        seq_embs, _ = self.semantic_flow(item_seq) # [B, L, D]

        # Contextual flow
        C_u_star, cft_attn, C_u0 = self.contextual_flow(seq_embs, context_signals)

        # Summarize past sequence semantics
        seq_mean = seq_embs.mean(dim=1)

        # CoSeCo bidirectional alignment
        Z_iu, A_iu, A_ui = self.coseco(seq_mean, C_u_star)

        # TDC temporal drift adaptation
        R_hat = self.tdc(Z_iu, time_seq, current_time)

        # MRSM relational knowledge transfer
        R_prime, pi_um = self.mrsm(R_hat)

        # Final unified user representation
        U_u_final = R_hat + R_prime

        return U_u_final, {
            "cft_attn": cft_attn,
            "A_iu": A_iu,
            "A_ui": A_ui,
            "pi_um": pi_um,
            "C_u0": C_u0,
            "C_u_star": C_u_star,
            "R_hat": R_hat
        }

    def score_user_item(self, U_u_final, target_item_ids):
        """
        Computes relevance scores between user representation and target item embeddings.
        """
        S_star_items, dam_attn = self.semantic_flow(target_item_ids) # [B, D]
        # Combined dot-product and non-linear projection
        dot_score = (U_u_final * S_star_items).sum(dim=-1, keepdim=True)
        mlp_score = self.score_mlp(torch.cat([U_u_final, S_star_items], dim=-1))
        scores = (dot_score + mlp_score).squeeze(-1)
        return scores, S_star_items, dam_attn

    def forward(self, batch):
        """
        Forward pass for training and inference.
        Returns positive prediction, negative prediction, embeddings for losses & metrics.
        """
        item_seq = batch["item_seq"]
        time_seq = batch["time_seq"]
        context = batch["context"]
        target_pos = batch["target_pos"]
        target_neg = batch["target_neg"]
        target_time = batch["target_time"]

        # Encode user under base context
        U_user, user_info = self.encode_user(item_seq, context, time_seq, target_time)

        # Predict scores for positive and negative items
        pos_scores, S_pos, dam_attn = self.score_user_item(U_user, target_pos)
        neg_scores, S_neg, _ = self.score_user_item(U_user, target_neg)

        # Encode user under perturbed context for Contextual Regularization Loss (Eq. 26)
        if "perturbed_context" in batch and batch["perturbed_context"] is not None:
            U_user_perturbed, _ = self.encode_user(item_seq, batch["perturbed_context"], time_seq, target_time)
            pos_scores_perturbed, _, _ = self.score_user_item(U_user_perturbed, target_pos)
        else:
            pos_scores_perturbed = pos_scores

        return {
            "pos_scores": pos_scores,
            "neg_scores": neg_scores,
            "pos_scores_perturbed": pos_scores_perturbed,
            "U_user": U_user,
            "S_pos": S_pos,
            "S_neg": S_neg,
            "user_info": user_info,
            "dam_attn": dam_attn,
        }
