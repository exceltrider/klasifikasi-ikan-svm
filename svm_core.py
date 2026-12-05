# Implementasi SVM (SMO + One-vs-One), StandardScaler, K-Fold, dan metrik evaluasi memakai NumPy

import json
import math
from pathlib import Path
import numpy as np


class StandardScalerNP:
    # Standardisasi Z-score: z = (x - mean) / std
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_dict(cls, data):
        scaler = cls()
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(data["scale"], dtype=np.float64)
        return scaler


def compute_kernel_matrix(X1, X2, kernel="rbf", gamma=0.125, degree=3, coef0=1.0):
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    if kernel == "linear":
        return X1 @ X2.T
    if kernel == "poly":
        return (gamma * (X1 @ X2.T) + coef0) ** degree
    if kernel == "rbf":
        sq1 = np.sum(X1 * X1, axis=1, keepdims=True)
        sq2 = np.sum(X2 * X2, axis=1, keepdims=True).T
        dist_sq = np.maximum(0.0, sq1 + sq2 - 2.0 * (X1 @ X2.T))
        return np.exp(-gamma * dist_sq)
    raise ValueError(f"Kernel tidak didukung: {kernel}")


class BinarySMOSVM:
    # SVM biner dengan algoritma Sequential Minimal Optimization (SMO)
    def __init__(
        self,
        C=10.0,
        kernel="rbf",
        gamma=0.125,
        degree=3,
        coef0=1.0,
        tol=1e-4,
        max_passes=80,
        max_iter=6000,
        seed=42,
    ):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.tol = float(tol)
        self.max_passes = int(max_passes)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self.support_vectors_ = None
        self.dual_coef_ = None
        self.alphas_ = None
        self.sv_y_ = None
        self.b_ = 0.0
        self.platt_a_ = -2.0
        self.platt_b_ = 0.0

    def _resolve_gamma(self, X):
        if self.gamma <= 0.0:
            var = float(np.var(X))
            return 1.0 / (X.shape[1] * var) if var > 1e-12 else 1.0 / max(1, X.shape[1])
        return self.gamma

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = X.shape[0]
        self.gamma = self._resolve_gamma(X)

        K = compute_kernel_matrix(
            X, X, kernel=self.kernel, gamma=self.gamma, degree=self.degree, coef0=self.coef0
        )
        alphas = np.zeros(n, dtype=np.float64)
        b = 0.0
        errors = -y.copy()
        rng = np.random.default_rng(self.seed)

        passes = 0
        iters = 0
        while passes < self.max_passes and iters < self.max_iter:
            num_changed = 0
            order = np.arange(n)
            rng.shuffle(order)

            for i in order:
                iters += 1
                if iters >= self.max_iter:
                    break
                Ei, yi, ai = errors[i], y[i], alphas[i]

                if (yi * Ei < -self.tol and ai < self.C) or (yi * Ei > self.tol and ai > 0.0):
                    non_bound = np.where((alphas > 1e-7) & (alphas < self.C - 1e-7))[0]
                    if non_bound.size > 1:
                        diffs = np.abs(Ei - errors[non_bound])
                        j = int(non_bound[int(np.argmax(diffs))])
                        if j == i:
                            j = int(rng.integers(0, n - 1))
                            if j >= i:
                                j += 1
                    else:
                        j = int(rng.integers(0, n - 1))
                        if j >= i:
                            j += 1

                    Ej, yj, aj = errors[j], y[j], alphas[j]

                    if yi != yj:
                        L = max(0.0, aj - ai)
                        H = min(self.C, self.C + aj - ai)
                    else:
                        L = max(0.0, ai + aj - self.C)
                        H = min(self.C, ai + aj)
                    if L >= H - 1e-12:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= -1e-12:
                        continue

                    aj_new = min(H, max(L, aj - yj * (Ei - Ej) / eta))
                    if abs(aj_new - aj) < 1e-6:
                        continue

                    ai_new = ai + yi * yj * (aj - aj_new)

                    b1 = b - Ei - yi * (ai_new - ai) * K[i, i] - yj * (aj_new - aj) * K[i, j]
                    b2 = b - Ej - yi * (ai_new - ai) * K[i, j] - yj * (aj_new - aj) * K[j, j]
                    if 0.0 < ai_new < self.C:
                        b_new = b1
                    elif 0.0 < aj_new < self.C:
                        b_new = b2
                    else:
                        b_new = 0.5 * (b1 + b2)

                    da = yi * (ai_new - ai)
                    db = yj * (aj_new - aj)
                    delta_b = b_new - b

                    alphas[i], alphas[j], b = ai_new, aj_new, b_new
                    errors += da * K[i, :] + db * K[j, :] + delta_b
                    num_changed += 1

            passes = passes + 1 if num_changed == 0 else 0

        sv_mask = alphas > 1e-6
        if not np.any(sv_mask):
            sv_mask = np.ones(n, dtype=bool)
        self.support_vectors_ = X[sv_mask].copy()
        self.alphas_ = alphas[sv_mask].copy()
        self.sv_y_ = y[sv_mask].copy()
        self.dual_coef_ = self.alphas_ * self.sv_y_
        self.b_ = float(b)

        self._fit_platt_scaling(self.decision_function(X), y)
        return self

    def _fit_platt_scaling(self, f, y):
        # Kalibrasi sigmoid Platt untuk mengubah skor margin ke probabilitas
        n_pos = float(np.sum(y > 0))
        n_neg = float(np.sum(y < 0))
        t = np.where(y > 0, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

        A = -2.0
        B = math.log((n_neg + 1.0) / (n_pos + 1.0))
        lr = 0.25
        for _ in range(500):
            z = np.clip(A * f + B, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(z))
            diff = t - p
            gA = float(np.mean(diff * f)) + 1e-4 * A
            gB = float(np.mean(diff)) + 1e-4 * B
            A -= lr * gA
            B -= lr * gB
            if abs(gA) < 1e-6 and abs(gB) < 1e-6:
                break
        self.platt_a_ = float(np.clip(A, -6.0, -0.5))
        self.platt_b_ = float(B)

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        K = compute_kernel_matrix(
            X, self.support_vectors_, kernel=self.kernel,
            gamma=self.gamma, degree=self.degree, coef0=self.coef0,
        )
        return K @ self.dual_coef_ + self.b_

    def predict_proba_positive(self, X):
        f = self.decision_function(X)
        z = np.clip(self.platt_a_ * f + self.platt_b_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(z))

    def to_dict(self):
        return {
            "C": self.C,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "b": self.b_,
            "platt_a": self.platt_a_,
            "platt_b": self.platt_b_,
            "support_vectors": self.support_vectors_.tolist(),
            "alphas": self.alphas_.tolist(),
            "sv_y": self.sv_y_.tolist(),
            "dual_coef": self.dual_coef_.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            C=data["C"], kernel=data["kernel"], gamma=data["gamma"],
            degree=data["degree"], coef0=data["coef0"],
        )
        obj.b_ = float(data["b"])
        obj.platt_a_ = float(data["platt_a"])
        obj.platt_b_ = float(data["platt_b"])
        obj.support_vectors_ = np.asarray(data["support_vectors"], dtype=np.float64)
        obj.alphas_ = np.asarray(data["alphas"], dtype=np.float64)
        obj.sv_y_ = np.asarray(data["sv_y"], dtype=np.float64)
        obj.dual_coef_ = np.asarray(data["dual_coef"], dtype=np.float64)
        return obj


class MultiClassSVM:
    # SVM multikelas One-vs-One (3 pasangan biner untuk patin, gabus, lele)
    def __init__(self, C=10.0, kernel="rbf", gamma=0.125, degree=3, coef0=1.0, seed=42):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.seed = int(seed)

        self.scaler_ = StandardScalerNP()
        self.classes_ = []
        self.models_ = {}
        self.class_centroids_ = {}
        self.class_radii_ = {}
        self.metadata_ = {}

    def fit(self, X, y, class_order=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = [c for c in class_order if np.any(y == c)] if class_order else sorted(set(y.tolist()))

        Xs = self.scaler_.fit_transform(X)
        self.models_ = {}
        self.class_centroids_ = {}
        self.class_radii_ = {}

        for cls in self.classes_:
            pts = Xs[y == cls]
            centroid = pts.mean(axis=0)
            dists = np.linalg.norm(pts - centroid, axis=1)
            self.class_centroids_[cls] = centroid
            self.class_radii_[cls] = float(max(np.percentile(dists, 95), 1.5))

        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                cls_a, cls_b = self.classes_[i], self.classes_[j]
                mask = (y == cls_a) | (y == cls_b)
                y_pair = np.where(y[mask] == cls_a, 1.0, -1.0)
                clf = BinarySMOSVM(
                    C=self.C, kernel=self.kernel, gamma=self.gamma,
                    degree=self.degree, coef0=self.coef0, seed=self.seed + i * 31 + j,
                )
                clf.fit(Xs[mask], y_pair)
                self.models_[f"{cls_a}__vs__{cls_b}"] = clf
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        Xs = self.scaler_.transform(X)
        n, k = Xs.shape[0], len(self.classes_)

        r_mat = np.zeros((n, k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                clf = self.models_[f"{self.classes_[i]}__vs__{self.classes_[j]}"]
                p_a = clf.predict_proba_positive(Xs)
                r_mat[:, i, j] = p_a
                r_mat[:, j, i] = 1.0 - p_a

        # Pairwise coupling (Wu-Lin-Weng) untuk menggabungkan probabilitas biner ke 3 kelas
        probs = np.full((n, k), 1.0 / k, dtype=np.float64)
        for s_idx in range(n):
            p = np.full(k, 1.0 / k, dtype=np.float64)
            Q = np.zeros((k, k), dtype=np.float64)
            for i in range(k):
                for j in range(k):
                    if i == j:
                        Q[i, i] = np.sum(r_mat[s_idx, :, i] ** 2) - r_mat[s_idx, i, i] ** 2
                    else:
                        Q[i, j] = -r_mat[s_idx, j, i] * r_mat[s_idx, i, j]
            for _ in range(80):
                Qp = Q @ p
                pQp = float(p @ Qp)
                max_diff = 0.0
                for t in range(k):
                    if Q[t, t] > 1e-12:
                        p_new = max(1e-6, p[t] + (-Qp[t] + pQp) / Q[t, t])
                        max_diff = max(max_diff, abs(p_new - p[t]))
                        p[t] = p_new
                p /= np.sum(p)
                if max_diff < 1e-6:
                    break
            probs[s_idx] = p

        return probs[0] if single else probs

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        Xs = self.scaler_.transform(X)
        n, k = Xs.shape[0], len(self.classes_)
        votes = np.zeros((n, k), dtype=np.float64)
        margin_tie = np.zeros((n, k), dtype=np.float64)

        for i in range(k):
            for j in range(i + 1, k):
                f = self.models_[f"{self.classes_[i]}__vs__{self.classes_[j]}"].decision_function(Xs)
                votes[:, i] += (f >= 0.0).astype(np.float64)
                votes[:, j] += (f < 0.0).astype(np.float64)
                margin_tie[:, i] += f
                margin_tie[:, j] -= f

        best_idx = np.argmax(votes + 1e-4 * np.tanh(margin_tie), axis=1)
        preds = np.array([self.classes_[idx] for idx in best_idx])
        return str(preds[0]) if single else preds

    def predict_detailed(self, x_vec):
        x_vec = np.asarray(x_vec, dtype=np.float64).reshape(1, -1)
        xs = self.scaler_.transform(x_vec)[0]
        probs = self.predict_proba(x_vec)[0]
        pred_label = self.predict(x_vec)[0]
        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(self.classes_)}

        dists = {cls: float(np.linalg.norm(xs - self.class_centroids_[cls])) for cls in self.classes_}
        min_cls = min(dists, key=dists.get)
        norm_dist = dists[min_cls] / max(self.class_radii_.get(min_cls, 2.5), 1.5)

        return {
            "label": pred_label,
            "confidence": prob_dict[pred_label],
            "probabilities": prob_dict,
            "normalized_distance": float(norm_dist),
            "z_scores": xs.tolist(),
        }

    def decision_details(self, x_vec):
        # Mengembalikan rincian lengkap 3 pasangan One-vs-One, voting, Platt, & probabilitas akhir
        x_arr = np.asarray(x_vec, dtype=np.float64).reshape(1, -1)
        xs = self.scaler_.transform(x_arr)[0]
        k = len(self.classes_)
        votes = {cls: 0.0 for cls in self.classes_}
        margin_tie = {cls: 0.0 for cls in self.classes_}
        pairs = {}

        for i in range(k):
            for j in range(i + 1, k):
                cls_a, cls_b = self.classes_[i], self.classes_[j]
                key = f"{cls_a}__vs__{cls_b}"
                clf = self.models_[key]
                sv = clf.support_vectors_
                diff = sv - xs.reshape(1, -1)
                dist_sq = np.sum(diff * diff, axis=1)
                if clf.kernel == "rbf":
                    k_vals = np.exp(-clf.gamma * dist_sq)
                else:
                    k_vals = compute_kernel_matrix(
                        xs.reshape(1, -1), sv, kernel=clf.kernel,
                        gamma=clf.gamma, degree=clf.degree, coef0=clf.coef0,
                    )[0]
                contribs = clf.dual_coef_ * k_vals
                f_val = float(np.sum(contribs) + clf.b_)
                z_platt = float(np.clip(clf.platt_a_ * f_val + clf.platt_b_, -30.0, 30.0))
                p_a = float(1.0 / (1.0 + math.exp(z_platt)))
                winner = cls_a if f_val >= 0.0 else cls_b

                votes[winner] += 1.0
                margin_tie[cls_a] += f_val
                margin_tie[cls_b] -= f_val

                pairs[key] = {
                    "cls_a": cls_a,
                    "cls_b": cls_b,
                    "n_sv": int(sv.shape[0]),
                    "b": float(clf.b_),
                    "platt_a": float(clf.platt_a_),
                    "platt_b": float(clf.platt_b_),
                    "dist_sq": dist_sq.tolist(),
                    "kernel_vals": k_vals.tolist(),
                    "contributions": contribs.tolist(),
                    "decision_score": f_val,
                    "winner": winner,
                    "platt_prob_a": p_a,
                    "platt_prob_b": float(1.0 - p_a),
                }

        final_scores = {
            cls: float(votes[cls] + 1e-4 * math.tanh(margin_tie[cls]))
            for cls in self.classes_
        }
        pred_label = max(self.classes_, key=lambda c: final_scores[c])
        probs = self.predict_proba(x_arr)[0]
        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(self.classes_)}
        return {
            "z_scores": xs.tolist(),
            "pairs": pairs,
            "votes": votes,
            "margin_tie": margin_tie,
            "final_scores": final_scores,
            "probabilities": prob_dict,
            "label": pred_label,
        }

    def total_support_vectors(self):
        return sum(m.support_vectors_.shape[0] for m in self.models_.values())

    def save_json(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "svm_fish_ovo_v1",
            "C": self.C,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "classes": list(self.classes_),
            "scaler": self.scaler_.to_dict(),
            "class_centroids": {k: v.tolist() for k, v in self.class_centroids_.items()},
            "class_radii": self.class_radii_,
            "models": {k: m.to_dict() for k, m in self.models_.items()},
            "metadata": self.metadata_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(
            C=data["C"], kernel=data["kernel"], gamma=data["gamma"],
            degree=data["degree"], coef0=data["coef0"],
        )
        obj.classes_ = list(data["classes"])
        obj.scaler_ = StandardScalerNP.from_dict(data["scaler"])
        obj.class_centroids_ = {k: np.asarray(v, dtype=np.float64) for k, v in data["class_centroids"].items()}
        obj.class_radii_ = {k: float(v) for k, v in data["class_radii"].items()}
        obj.models_ = {k: BinarySMOSVM.from_dict(m) for k, m in data["models"].items()}
        obj.metadata_ = data.get("metadata", {})
        return obj


def stratified_train_test_split(y, test_size=0.2, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in sorted(set(y.tolist())):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def stratified_kfold_splits(y, k=5, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in sorted(set(y.tolist())):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for pos, sample_i in enumerate(idx):
            folds[pos % k].append(int(sample_i))
    all_idx = set(range(len(y)))
    return [
        (np.array(sorted(all_idx - set(folds[f]))), np.array(sorted(folds[f])))
        for f in range(k)
    ]


def compute_classification_metrics(y_true, y_pred, classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = list(classes)
    k = len(classes)
    c2i = {c: idx for idx, c in enumerate(classes)}

    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[c2i[str(t)], c2i[str(p)]] += 1

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = correct / total if total else 0.0

    per_class = {}
    prec_list, rec_list, f1_list, sup_list = [], [], [], []
    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": prec, "recall": rec, "f1_score": f1,
            "support": support, "tp": tp, "fp": fp, "fn": fn,
        }
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        sup_list.append(support)

    sup_arr = np.array(sup_list, dtype=np.float64)
    total_sup = float(sup_arr.sum()) if sup_arr.sum() > 0 else 1.0
    return {
        "classes": classes,
        "confusion_matrix": cm.tolist(),
        "total": total,
        "correct": correct,
        "accuracy": float(accuracy),
        "per_class": per_class,
        "macro_precision": float(np.mean(prec_list)),
        "macro_recall": float(np.mean(rec_list)),
        "macro_f1": float(np.mean(f1_list)),
        "weighted_precision": float(np.sum(np.array(prec_list) * sup_arr) / total_sup),
        "weighted_recall": float(np.sum(np.array(rec_list) * sup_arr) / total_sup),
        "weighted_f1": float(np.sum(np.array(f1_list) * sup_arr) / total_sup),
    }
