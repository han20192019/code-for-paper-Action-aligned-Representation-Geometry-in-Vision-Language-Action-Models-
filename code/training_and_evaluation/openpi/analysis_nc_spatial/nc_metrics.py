import h5py
import numpy as np
import os

#start calculating NC
import numpy as np
from collections import defaultdict

def compute_nc1_cdnv(arrays, labels, k=0):
    """
    arrays: (N, d) numpy array of embeddings
    labels: iterable of length N with class labels (NOT remapped)
    k: exponent modifier (paper uses k=2)
    """

    arrays = np.asarray(arrays)
    labels = np.asarray(labels)

    # ----- Collect samples by their actual label -----
    unique_labels = np.unique(labels)
    C = len(unique_labels)
    d = arrays.shape[1]

    # Create dictionary: label -> list of rows
    class_vectors = {lab: [] for lab in unique_labels}
    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)

    # Convert lists to arrays
    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    # ----- Compute class means μ_c -----
    mu = {}
    for lab in unique_labels:
        mu[lab] = class_vectors[lab].mean(axis=0)

    # ----- Compute class variances σ_c² -----
    sigma2 = {}
    for lab in unique_labels:
        diff = class_vectors[lab] - mu[lab]
        sigma2[lab] = np.mean(np.sum(diff * diff, axis=1))  # average squared norm

    # ----- Compute pairwise CDNV -----
    cdnv_values = []

    labs = list(unique_labels)
    for i in range(C):
        for j in range(i + 1, C):
            c, c2 = labs[i], labs[j]

            mu_dist = np.linalg.norm(mu[c] - mu[c2])
            if mu_dist < 1e-12:
                continue  # avoid division by zero

            numerator = (sigma2[c] + sigma2[c2]) / 2
            denominator = mu_dist ** (2 + k)

            cdnv = numerator / denominator
            cdnv_values.append(cdnv)

    # final NC1 value = mean off-diagonal CDNV
    nc1 = np.mean(cdnv_values)

    return nc1, np.log(nc1)

def compute_g_nc2(arrays, labels):
    """
    Computes Hyperspherical Uniformity (NC2) exactly as in Eq (7):
        log( || μ_c_norm - μ_c'_norm ||^-1 )
    Does NOT remap labels.
    """
    arrays = np.asarray(arrays)
    labels = np.asarray(labels)

    # ----- Collect class samples -----
    unique_labels = np.unique(labels)
    C = len(unique_labels)
    d = arrays.shape[1]

    class_vectors = {lab: [] for lab in unique_labels}
    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)
    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    # ----- Compute μ_c -----
    mu = {lab: class_vectors[lab].mean(axis=0) for lab in unique_labels}

    # ----- Compute global mean μ_bar -----
    mu_bar = np.mean(arrays, axis=0)

    # ----- Center and normalize mean vectors -----
    mu_norm = {}
    for lab in unique_labels:
        centered = mu[lab] - mu_bar
        norm = np.linalg.norm(centered) + 1e-12
        mu_norm[lab] = centered / norm

    # ----- Compute pairwise log inverse distances -----
    labs = list(unique_labels)
    values = []

    for i in range(C):
        for j in range(i + 1, C):
            c, c2 = labs[i], labs[j]

            dist = np.linalg.norm(mu_norm[c] - mu_norm[c2])
            dist = max(dist, 1e-12)  # avoid log(0)
            val = np.log(1.0 / dist)  # Eq (7)
            values.append(val)

    values = np.array(values)

    # NC2 metric used in paper = CoV of pairwise values
    nc2_cov = np.std(values)/abs(np.mean(values))

    return nc2_cov

def compute_nc2_equinormness_and_equiangularity(arrays, labels):
    """
    Computes:
    - Equinormness (Eq. 5): CoV of log ||μ_c - μ̄||
    - Equiangularity (Eq. 6): CoV of pairwise interference (cosine similarity)

    arrays : (N, d) embeddings
    labels : (N,) class labels (NOT remapped)
    """

    arrays = np.asarray(arrays)
    labels = np.asarray(labels)

    # --------------------------------------------------
    # 1. Compute class means μ_c
    # --------------------------------------------------
    unique_labels = np.unique(labels)
    class_vectors = {lab: [] for lab in unique_labels}

    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)

    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    mu = {lab: class_vectors[lab].mean(axis=0) for lab in unique_labels}

    # --------------------------------------------------
    # 2. Compute global mean μ̄
    # --------------------------------------------------
    mu_bar = np.mean(arrays, axis=0)

    # --------------------------------------------------
    # 3. EQUINORMNESS (Equation 5)
    #    CoV of log ||μ_c − μ̄||
    # --------------------------------------------------
    mu_dif = []
    for lab in unique_labels:
        v = mu[lab] - mu_bar
        mu_dif.append(np.log(np.linalg.norm(v)))
    mu_dif = np.array(mu_dif)
    equinormness_cov = np.std(mu_dif)/abs(np.mean(mu_dif))
    
    # --------------------------------------------------
    # 4. EQUIANGULARITY (Equation 6)
    #    CoV of pairwise interference (cosine similarity)
    # --------------------------------------------------
    # Normalize centered means
    mu_norm = {}
    for lab in unique_labels:
        v = mu[lab] - mu_bar
        mu_norm[lab] = v / (np.linalg.norm(v) + 1e-12)

    labs = list(unique_labels)
    interference = []

    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            c, c2 = labs[i], labs[j]
            val = np.dot(mu_norm[c], mu_norm[c2]) 
            interference.append(val)

    interference = np.array(interference)
    equiangularity_cov = np.std(interference)/abs(np.mean(interference))

    return equinormness_cov, equiangularity_cov, np.abs(np.mean(interference - (-1/(len(labs)-1)))), np.abs(np.median(interference - (-1/(len(labs)-1))))

def compute_nc3(arrays, labels, W):
    """
    arrays : (N, d) embeddings
    labels : (N,) class labels (NOT remapped)
    W      : classifier weight matrix, shape (C, d),
            where row index = class ID
    """
    arrays = np.asarray(arrays)
    labels = np.asarray(labels)
    W = np.asarray(W)

    # ------------------------------
    # 1. Collect class means μ_c
    # ------------------------------
    unique_labels = np.unique(labels)
    C = len(unique_labels)
    d = arrays.shape[1]

    class_vectors = {lab: [] for lab in unique_labels}
    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)
    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    # Compute μ_c
    mu = {lab: class_vectors[lab].mean(axis=0) for lab in unique_labels}

    # ------------------------------
    # 2. Compute global mean μ̄
    # ------------------------------
    mu_bar = np.mean(arrays, axis=0)

    # ------------------------------
    # 3. Normalize (μ_c − μ̄)
    # ------------------------------
    mu_norm = {}
    for lab in unique_labels:
        centered = mu[lab] - mu_bar
        norm = np.linalg.norm(centered) + 1e-12
        mu_norm[lab] = centered / norm

    # ------------------------------
    # 4. Normalize classifier weights w_c
    # ------------------------------
    # W is (C, d) with row index equal to class id
    W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

    # ------------------------------
    # 5. Compute cosine similarities (Eq. 8)
    # ------------------------------
    sims = []
    for lab in unique_labels:
        w_c = W_norm[lab]       # row = class id
        mu_c = mu_norm[lab]
        sims.append(np.linalg.norm(w_c - mu_c))

    sims = np.array(sims)

    nc3_avg = sims.mean()

    return nc3_avg

def compute_u_nc3(arrays, labels, W):
    """
    arrays : (N, d) embeddings
    labels : (N,) class labels (NOT remapped)
    W      : classifier weight matrix, shape (C, d),
            where row index = class ID
    """
    arrays = np.asarray(arrays)
    labels = np.asarray(labels)
    W = np.asarray(W)

    # ------------------------------
    # 1. Collect class means μ_c
    # ------------------------------
    unique_labels = np.unique(labels)
    C = len(unique_labels)
    d = arrays.shape[1]

    class_vectors = {lab: [] for lab in unique_labels}
    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)
    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    # Compute μ_c
    mu = {lab: class_vectors[lab].mean(axis=0) for lab in unique_labels}

    # ------------------------------
    # 2. Compute global mean μ̄
    # ------------------------------
    mu_bar = np.mean(arrays, axis=0)

    # ------------------------------
    # 3. Normalize (μ_c − μ̄)
    # ------------------------------
    mu_norm = {}
    for lab in unique_labels:
        centered = mu[lab] - mu_bar
        norm = np.linalg.norm(centered) + 1e-12
        mu_norm[lab] = centered / norm

    # ------------------------------
    # 4. Normalize classifier weights w_c
    # ------------------------------
    # W is (C, d) with row index equal to class id
    W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

    # ------------------------------
    # 5. Compute cosine similarities (Eq. 8)
    # ------------------------------
    sims = []
    for lab in unique_labels:
        w_c = W_norm[lab]       # row = class id
        mu_c = mu_norm[lab]
        sims.append(np.dot(w_c, mu_c))

    sims = np.array(sims)

    # ------------------------------
    # 6. NC3 = mean similarity
    #    UN-C3 = CoV = std / mean
    # ------------------------------
    nc3_cov = sims.std() / sims.mean()

    return nc3_cov

def compute_nc4(arrays, labels, W):
    """
    arrays : (N, d) embeddings
    labels : (N,) class labels (not used directly, but returned)
    W      : (C, d) classifier weight matrix (row c = w_c)
    """

    arrays = np.asarray(arrays)   # (N, d)
    W = np.asarray(W)             # (C, d)

    # -----------------------------------------------------
    # 1. Compute class means μ_c
    # -----------------------------------------------------
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    # group embeddings by class
    class_vectors = {lab: [] for lab in unique_labels}
    for x, lab in zip(arrays, labels):
        class_vectors[lab].append(x)
    for lab in unique_labels:
        class_vectors[lab] = np.vstack(class_vectors[lab])

    # compute μ_c
    mu = {lab: class_vectors[lab].mean(axis=0) for lab in unique_labels}

    # create stacked μ: shape (C, d) aligned to class id
    C = W.shape[0]
    d = W.shape[1]
    mu_mat = np.zeros((C, d))
    for lab in unique_labels:
        mu_mat[lab] = mu[lab]   # row = class id

    # -----------------------------------------------------
    # 2. Linear classifier prediction: argmax W h
    # -----------------------------------------------------
    # logits = arrays @ W^T
    logits = arrays @ W.T      # (N, C)
    pred_linear = np.argmax(logits, axis=1)

    # -----------------------------------------------------
    # 3. NCC prediction using Eq. 12:
    #    argmax_c ( 2 h·μ_c - ||μ_c||^2 )
    # -----------------------------------------------------
    mu_norm_sq = np.sum(mu_mat * mu_mat, axis=1)    # ||μ_c||^2, shape (C,)
    ncc_scores = 2.0 * (arrays @ mu_mat.T) - mu_norm_sq  # (N, C)
    pred_ncc = np.argmax(ncc_scores, axis=1)

    # -----------------------------------------------------
    # 4. NC4 = agreement rate
    # -----------------------------------------------------
    nc4_value = np.mean(pred_linear == pred_ncc)

    return nc4_value


import torch

@torch.no_grad()
def compute_nc4_torch(arrays, labels, W, device="cuda", return_preds=False):
    """
    GPU torch version of NC4.

    arrays : (N, d) numpy array or torch tensor (embeddings h)
    labels : (N,) numpy array or torch tensor (int64 class ids, assumed in [0, C-1])
    W      : (C, d) or (d, C) numpy array or torch tensor (row c = w_c if (C,d))

    Returns
    -------
    nc4_value : float
        Agreement rate between MAP and NCC.
    """
    # ---- move to torch / device ----
    H = arrays if torch.is_tensor(arrays) else torch.as_tensor(arrays)
    y = labels if torch.is_tensor(labels) else torch.as_tensor(labels)
    Wt = W if torch.is_tensor(W) else torch.as_tensor(W)

    H = H.to(device=device)
    y = y.to(device=device, dtype=torch.long)
    Wt = Wt.to(device=device)

    if H.ndim != 2:
        raise ValueError(f"arrays must be (N,d), got {tuple(H.shape)}")
    if y.ndim != 1 or y.shape[0] != H.shape[0]:
        raise ValueError(f"labels must be (N,), got {tuple(y.shape)}")
    if Wt.ndim != 2:
        raise ValueError(f"W must be 2D, got {tuple(Wt.shape)}")

    N, d = H.shape

    # Ensure W is (C, d)
    if Wt.shape[1] == d:
        W_cd = Wt
    elif Wt.shape[0] == d:
        W_cd = Wt.t()
    else:
        raise ValueError(f"W must be (C,d) or (d,C) with d={d}; got {tuple(Wt.shape)}")

    C = W_cd.shape[0]

    if torch.any(y < 0) or torch.any(y >= C):
        ymin, ymax = int(y.min().item()), int(y.max().item())
        raise ValueError(f"labels must be in [0,{C-1}] to align with W rows; got range [{ymin},{ymax}]")

    # -----------------------------------------------------
    # 1. Compute class means μ_c (GPU, vectorized)
    #    sums[c] = sum_{i: y_i=c} H_i
    # -----------------------------------------------------
    sums = torch.zeros((C, d), device=device, dtype=H.dtype)
    sums.index_add_(0, y, H)  # accumulate sums per class

    counts = torch.bincount(y, minlength=C).to(device=device)  # (C,)
    mu_mat = torch.zeros_like(sums)
    nonempty = counts > 0
    mu_mat[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)

    # -----------------------------------------------------
    # 2. Linear/MAP prediction: argmax_c <w_c, h>
    # -----------------------------------------------------
    # logits = H @ W_cd.t()                  # (N, C)
    # pred_linear = torch.argmax(logits, 1)  # (N,)
    pred_linear = y

    # -----------------------------------------------------
    # 3. NCC prediction using Eq. 12:
    #    argmax_c ( 2 h·μ_c - ||μ_c||^2 )
    # -----------------------------------------------------
    mu_norm_sq = (mu_mat * mu_mat).sum(dim=1)                 # (C,)
    ncc_scores = 2.0 * (H @ mu_mat.t()) - mu_norm_sq.unsqueeze(0)  # (N, C)
    pred_ncc = torch.argmax(ncc_scores, 1)                    # (N,)

    # -----------------------------------------------------
    # 4. NC4 agreement rate
    # -----------------------------------------------------
    nc4_value = (pred_linear == pred_ncc).float().mean()

    if return_preds:
        return float(nc4_value.item()), pred_linear.detach().cpu(), pred_ncc.detach().cpu()

    return float(nc4_value.item())