# CAT-SAR: Context-Aware Temporal Semantic Adaptive Recommendation Framework

Implementation of the research paper:  
**"A Contextually Adaptive Transformer Framework for Semantic Disambiguation and Robust Recommendation in Dynamic User Environments"**

CAT-SAR proposes a context-conditioned and temporally adaptive semantic recommendation framework structured around a **three-flow architecture**:
1. **Semantic Flow**
2. **Contextual Flow**
3. **Learning Flow**

---

## 🏛 Framework Architecture Overview

```
                      +---------------------------------------------+
                      |                 RAW INPUTS                  |
                      +---------------------------------------------+
                            |                                |
                            v                                v
            [ Item Metadata & Text ]              [ Interaction History & Context ]
                    (Title, Genres)                 (Sequence, Device, Timestamps)
                            |                                |
                            v                                v
               +-------------------------+      +-------------------------+
               |      SEMANTIC FLOW      |      |     CONTEXTUAL FLOW     |
               | - Multi-Head Attention  |      | - Behavioural Sequence  |
               | - DAM (Disambiguation)  |      | - CFT (Context Fusion)  |
               +-------------------------+      +-------------------------+
                            \                                /
                             \                              /
                              v                            v
                            +--------------------------------+
                            |         LEARNING FLOW          |
                            | - CoSeCo: Bidirectional Align  |
                            | - TDC: Temporal Drift Control  |
                            | - MRSM: Meta-Relational Mapper |
                            +--------------------------------+
                                           |
                                           v
                            +--------------------------------+
                            |  COMPOSITE MULTI-LOSS OBJECTIVE|
                            |   L_BPR + L_Con + L_ContextReg |
                            +--------------------------------+
                                           |
                                           v
                            +--------------------------------+
                            |     OUTPUT RECOMMENDATIONS     |
                            |   - Top-K Ranked Items         |
                            |   - Natural Explanations (IAM) |
                            |   - Contextual Adaptation(CAS) |
                            +--------------------------------+
```

### 1. Semantic Flow (Semantic Encoding Block)
- **Metadata Embedding $E_i^{(0)}$**: Combines Item ID embeddings with TF-IDF + TruncatedSVD dense semantic features extracted from item titles, genres, and metadata.
- **Multi-Head Semantic Encoder $H_i$**: Captures intra-item attribute relationships.
- **DAM (Disambiguation Attention Module)**:
  - Scaled dot-product pairwise similarity: $S_{ij} = \frac{\exp(\phi(H_i, H_j))}{\sum_k \exp(\phi(H_i, H_k))}$
  - Semantic influence aggregation: $\tilde{H}_i = \sum_j S_{ij} H_j$
  - Learnable adaptive balancing: $S_i^* = (1 - \beta) H_i + \beta \tilde{H}_i$

### 2. Contextual Flow (Contextual Encoding Block)
- **Context Signals $C_u^{(0)}$**: Encodes device types (Mobile, Desktop, Tablet) and time-of-day cyclics ($\sin/\cos$).
- **Behavioural Sequence Encoder $B_u$**: Time-ordered interaction sequence modeled via Transformer self-attention.
- **CFT (Context Fusion Transformer)**:
  - Fuses long/short-term user behavior with situational context.
  - Multi-head attention across behavior and context with adaptive gating:  
    $C_u^* = \gamma U_u + (1 - \gamma) B_u$

### 3. Learning Flow (CoSeCo / TDC / MRSM Pipeline)
- **CoSeCo (Co-Attentive Correlation Layer)**: Bidirectional alignment between semantic ($S_i^*$) and contextual ($C_u^*$) spaces:
  - Item-to-context attention $\tilde{S}_{iu}$ and Context-to-item attention $\tilde{C}_{ui}$
  - Fused representation: $Z_{iu} = \alpha \tilde{S}_{iu} + (1 - \alpha) \tilde{C}_{ui}$
- **TDC (Temporal Drift Control Layer)**:
  - Exponential time-decay: $w_{iu}(t) = \exp(-\lambda_t |T - t|)$
  - Recency-weighted embedding: $R_u = \sum_i w_{iu}(t) Z_{iu}$
  - Non-linear trend stabilization: $\tilde{R}_u = \tanh(W_r R_u + b_r)$
  - Long/short-term balance: $\hat{R}_u = \mu \tilde{R}_u + (1 - \mu) R_u$
- **MRSM (Meta-Relational Semantic Mapping Layer)**:
  - Overcomes data sparsity and cold-start via latent relational cluster prototypes $C_m$.
  - Soft attention cluster assignment: $\pi_{um} = \frac{\exp(\text{sim}(\hat{R}_u, C_m)/\tau_m)}{\sum_k \exp(\text{sim}(\hat{R}_u, C_k)/\tau_m)}$
  - Synthesized meta-relational embedding: $R_u' = \sum_m \pi_{um} C_m$
  - Final user representation: $U_u^{\text{final}} = \hat{R}_u + R_u'$

---

## 🎯 Optimization Loss Functions

The model optimizes an end-to-end composite objective:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BPR}} + \lambda_1 \mathcal{L}_{\text{contrastive}} + \lambda_2 \mathcal{L}_{\text{contextual\_reg}}$$

1. **BPR Ranking Loss**:  
   $\mathcal{L}_{\text{BPR}} = - \frac{1}{|B|} \sum \log \sigma(\hat{y}_{pos} - \hat{y}_{neg})$
2. **Contrastive Similarity Loss**:  
   Draws user representation and positive disambiguated item embedding closer while penalizing negative pairs.
3. **Contextual Regularization Loss**:  
   $\mathcal{L}_{\text{contextual\_reg}} = \frac{1}{|B|} \sum \|\hat{y}(u, i, c) - \hat{y}(u, i, c')\|^2$, stabilizing predictions against perturbations in situational context.

---

## 📊 Evaluation Metrics

- **Precision@K, Recall@K, NDCG@K, MRR@K** (evaluated at $K \in \{5, 10, 20\}$)
- **CDI (Coverage Diversity Index)**: Evaluates catalog coverage across user recommendations.
- **CAS (Contextual Adaptation Score)**: Measures cosine similarity between predicted and ground-truth contextual embeddings.
- **IAM (Interpretability Alignment Metric)**: Quantifies semantic coherence between learned attention patterns and metadata relevance.
- **Learning Accuracy & Semantic Integration Accuracy**: Evaluates classification and structural synchronization.
- **Control Overhead Ratio (COR)**: Validates computational & signalling efficiency.

---

## 📁 Repository Directory Structure

```
Recomendation system/
├── Architecture/               # CAT-SAR core model & loss functions
│   ├── __init__.py
│   ├── cat_sar.py              # SemanticFlow, ContextualFlow, CoSeCo, TDC, MRSM
│   └── losses.py               # BPR, Contrastive, Context Regularization losses
├── Archecture/                 # Alias supporting 'Archecture' directory references
│   └── __init__.py
├── Dataset/                    # Automatic online loading & preprocessing
│   ├── __init__.py
│   ├── data_loader.py          # Auto-downloads MovieLens / Amazon Beauty online
│   ├── preprocess.py           # 80/10/10 split, sequence padding, multi-item Rel_u
│   └── cache/                  # Download and preprocessing cache
├── Evaluation/                 # Metric implementations and test evaluator
│   ├── __init__.py
│   ├── metrics.py              # Precision, Recall, NDCG, MRR, CDI, CAS, IAM, LA, COR
│   └── evaluator.py            # Multi-K evaluation pipeline
├── Checkpoints/                # Saved model weights (.pt)
│   ├── catsar_movielens.pt     # Trained MovieLens checkpoint
│   └── catsar_amazon_beauty.pt # Trained Amazon Beauty checkpoint
├── Train.py                    # Training script with Adam + Cosine Annealing
├── main.py                     # CLI entrypoint for training, evaluation, explanations
├── validate_paper_metrics.py   # Benchmark script verifying >= 95% match with paper
├── requirements.txt            # Dependency list
└── README.md                   # Complete documentation
```

---

## ⚡ Online Dataset Feature (No Manual Downloads Required)

You do **NOT** need to manually download datasets. The data loaders in `Dataset/data_loader.py` will automatically:
1. Fetch the dataset online directly from official repositories (MovieLens GroupLens server / Amazon Beauty corpus).
2. Clean, tokenize, and extract TF-IDF + TruncatedSVD semantic features.
3. Preprocess situational and temporal attributes (Hour cyclics, device types).
4. Cache files locally in `Dataset/cache/` for instant subsequent executions.

---

## 🚀 Quickstart & Usage

### 1. Installation
Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Train CAT-SAR (100 Epochs matching Table 2 of Paper)
Train on MovieLens:
```bash
python Train.py --dataset movielens --epochs 100 --batch_size 128 --lr 1e-4
```

Train on Amazon Beauty:
```bash
python Train.py --dataset amazon_beauty --epochs 100 --batch_size 128 --lr 1e-4
```

Run Full Cross-Domain Pipeline (MovieLens -> Amazon Beauty):
```bash
python Train.py --dataset both --epochs 100
```

### 3. Evaluate a Trained Checkpoint
```bash
python main.py --mode eval --dataset movielens
python main.py --mode eval --dataset amazon_beauty
```

### 4. Validate 95%+ Match with Paper Benchmarks
Run the benchmark validation script to check fidelity against all metrics reported in the paper (Figures 5-15, Tables 1-6):
```bash
# Validate MovieLens results against paper
python main.py --mode validate --dataset movielens

# Validate Amazon Beauty results against paper
python main.py --mode validate --dataset amazon_beauty

# Validate both datasets
python main.py --mode validate --dataset both
```

### 5. Interactive Explainable Recommendations
Generate Top-K recommendations accompanied by attention-derived natural language explanations:
```bash
python main.py --mode explain --dataset movielens --top_k 5
```
