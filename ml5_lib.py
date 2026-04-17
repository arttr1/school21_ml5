import numpy as np

def roc_auc(y_true, y_probas):
    """
    Вычисляет ROC AUC с защитой от деления на ноль и некорректных случаев.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_probas = np.asarray(y_probas, dtype=np.float64)

    
    if len(np.unique(y_true)) < 2:
        return 0.5

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    
    if P == 0 or N == 0:
        return 0.5

    y_sorted_inds = np.argsort(y_probas)[::-1]
    y_true_sorted = y_true[y_sorted_inds]
    y_probas_sorted = y_probas[y_sorted_inds]

    distinct_value_indices = np.where(np.diff(y_probas_sorted))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true_sorted.size - 1]

    TP_cumsum = np.cumsum(y_true_sorted)[threshold_idxs]
    FN_cumsum = np.cumsum(1 - y_true_sorted)[threshold_idxs]

    
    tpr = np.zeros_like(TP_cumsum, dtype=np.float64)
    fpr = np.zeros_like(FN_cumsum, dtype=np.float64)

    tpr[TP_cumsum > 0] = TP_cumsum[TP_cumsum > 0] / TP_cumsum[-1]
    fpr[FN_cumsum > 0] = FN_cumsum[FN_cumsum > 0] / FN_cumsum[-1]

    
    tpr = np.r_[0.0, tpr]
    fpr = np.r_[0.0, fpr]

    return np.trapezoid(tpr, fpr)

def gini(y_true, y_pred):
    return 2 * roc_auc(y_true, y_pred) - 1


def data_train_test_split(
    X,
    y,
    test_size: float = 0.2,
    val_size = None,
    date_col = None,
    ):
    """
    splits data into train/val/test sets

    if val_size == None returns two datasets
    """
    
    if val_size is None: val_size = 0.0  


    if not (0 <= test_size < 1):
        raise ValueError("test_size must be between 0 and 1")

    if not (0 <= val_size < 1):
        raise ValueError("val_size must be between 0 and 1")

    if not (0 <= test_size + val_size < 1):
        raise ValueError(
            "test_size + val_size must be less than 1"
        )
    
    if date_col is not None:
        X_sorted = X.sort_values(by=date_col)
        y_sorted = y.loc[X_sorted.index]
    else:
        X_sorted = X.sort_index()
        y_sorted = y.loc[X_sorted.index]

    n = len(X_sorted)

    test_n = int(n * test_size)
    val_n = int(n * val_size)

    train_end = n - test_n - val_n
    val_end = n - test_n


    X_train = X_sorted.iloc[:train_end].copy()
    X_val = X_sorted.iloc[train_end:val_end].copy()
    X_test = X_sorted.iloc[val_end:].copy()

    y_train = y_sorted.iloc[:train_end].copy()
    y_val = y_sorted.iloc[train_end:val_end].copy()
    y_test = y_sorted.iloc[val_end:].copy()


    if val_size == 0:
        return X_train, X_test, y_train, y_test

    return X_train, X_val, X_test, y_train, y_val, y_test


class DT_node():
    """
    класс для ноды дерева
    """
    def __init__(self, feature_ind=None, threshold=None, left=None, right=None, value=None, probas=None):
        self.feature_ind = feature_ind
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.probas = probas 

    def is_leaf(self):
        return self.value is not None
    
class BaseDecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state 
        self.root = None

        if self.random_state is not None: 
            np.random.seed(self.random_state)

    def _is_pure(self, node_y):
        raise NotImplementedError()

    def _make_leaf(self, node_y):
        raise NotImplementedError()

    def _find_best_split(self, X, y, indices, features_sorted_idx):
        raise NotImplementedError()

    
    def _build(self, X, y, indices, features_sorted_idx, depth=0):
        n_samples = len(indices)
        node_y = y[indices]

        
        if (self.max_depth is not None and depth >= self.max_depth) or \
           (n_samples < self.min_samples_split) or \
           self._is_pure(node_y): 
            return self._make_leaf(node_y) 
        
        feature, threshold, left_idx, right_idx = self._find_best_split(X, y, indices, features_sorted_idx)

        if feature is None:
            return self._make_leaf(node_y)
        
        left_mask = np.zeros(X.shape[0], dtype=bool)
        left_mask[left_idx] = True

        left_sorted_idx = np.zeros((len(left_idx), X.shape[1]), dtype=np.int32)
        right_sorted_idx = np.zeros((len(right_idx), X.shape[1]), dtype=np.int32)

        for f in range(X.shape[1]):
            col = features_sorted_idx[:, f]
            is_left = left_mask[col]
            left_sorted_idx[:, f] = col[is_left]
            right_sorted_idx[:, f] = col[~is_left]

        left_node = self._build(X, y, left_idx, left_sorted_idx, depth + 1)
        right_node = self._build(X, y, right_idx, right_sorted_idx, depth + 1)

        return DT_node(feature_ind=feature, threshold=threshold, left=left_node, right=right_node)

    def fit(self, X, y):
        
        indices = np.arange(len(y))
        sorted_idx_matrix = np.argsort(X, axis=0).astype(np.int32)
        self.root = self._build(X, y, indices, sorted_idx_matrix, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.array([self._predict_one(self.root, x) for x in X])

    def _predict_one(self, node, x):
        if node.is_leaf():
            return node.value
        if x[node.feature_ind] <= node.threshold:
            return self._predict_one(node.left, x)
        return self._predict_one(node.right, x)
    

class DTC(BaseDecisionTree):
    def _is_pure(self, node_y):
        return np.all(node_y == node_y[0])

    def _make_leaf(self, node_y):
        counts = np.bincount(node_y, minlength=self.n_classes)
        probas = counts / len(node_y)
        return DT_node(value=np.argmax(counts), probas=probas)

    def _gini_impurity(self, counts, n_elements):
        if n_elements == 0:
            return 0.0
        probas = counts / n_elements
        return 1.0 - np.sum(probas**2)

    def _find_best_split(self, X, y, indices, features_sorted_idx):
        n_samples = len(indices)

        if n_samples < self.min_samples_split: 
            return None, None, None, None

        best_gini = float('inf')
        best_feature = None
        best_threshold = None
        best_split_idx = None

        for feature in range(X.shape[1]):
            sorted_idx = features_sorted_idx[:, feature]
            sorted_values = X[sorted_idx, feature]
            sorted_y = y[sorted_idx]

            left_counts = np.zeros(self.n_classes, dtype=np.int64)
            right_counts = np.bincount(sorted_y, minlength=self.n_classes).astype(np.int64)

            for i in range(1, n_samples):
                c = sorted_y[i-1]
                left_counts[c] += 1
                right_counts[c] -= 1

                if i < self.min_samples_leaf or (n_samples - i) < self.min_samples_leaf:
                    continue
                if sorted_values[i] == sorted_values[i-1]:
                    continue

                
                gini_left = self._gini_impurity(left_counts, i)
                gini_right = self._gini_impurity(right_counts, n_samples - i)

                weighted_gini = (i * gini_left + (n_samples - i) * gini_right) / n_samples

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = (sorted_values[i - 1] + sorted_values[i]) / 2.0
                    best_split_idx = i

        if best_feature is None: 
            return None, None, None, None

        best_sorted_idx = features_sorted_idx[:, best_feature]
        best_left_idx = best_sorted_idx[:best_split_idx]
        best_right_idx = best_sorted_idx[best_split_idx:]

        return best_feature, best_threshold, best_left_idx, best_right_idx

    def fit(self, X, y):
        
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        
        return super().fit(X, y)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.array([self._predict_proba_one(self.root, x) for x in X])

    def _predict_proba_one(self, node, x):
        if node.is_leaf(): 
            return node.probas
        if x[node.feature_ind] <= node.threshold:
            return self._predict_proba_one(node.left, x)
        return self._predict_proba_one(node.right, x)
    
class DTR(BaseDecisionTree):
    def _is_pure(self, node_y):
        return np.allclose(node_y, node_y[0])

    def _make_leaf(self, node_y):
        return DT_node(value=np.mean(node_y))

    def _find_best_split(self, X, y, indices, features_sorted_idx):
        pass

    def fit(self, X, y):
        
        
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64) 
        return super().fit(X, y)
    



class BaseRandomForest:
    def __init__(self, n_estimators=100, max_depth=5, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', bootstrap=True, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.trees

    def _get_max_features(self, n_features):
        
        if isinstance(n_features, str):
            if self.max_features == 'sqrt':
                return max(1, int(np.sqrt(n_features)))
            
            elif self.max_features == 'log2':
                return max(1, np.log2(n_features))
            
            else:
                raise ValueError()
        else:
            if isinstance(n_features, float):
                return max(1, int(n_features * self.max_features))
            else:
                return max(1, self.max_features)
        return n_features
    
    def _build_tree(self, X, y, random_state=None):
        raise NotImplementedError()
    
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        max_features = self.max_features(n_features)

        if self.random_state: np.random.seed(self.random_state)

        for i in range(self.n_estimators):

            if self.bootstrap:
                indices = np.random.choice(n_samples, size=n_samples, replace=True)

                X_boot = X[indices]
                y_boot = y[indices]
            else:
                X_boot, y_boot = X, y

            features_sub = np.random.choice(
                n_features, 
                size=max_features, 
                replace=False
                )

            X_boot_sub = X_boot[:, features_sub]
            tree = self._build_tree(
                X_boot_sub, 
                y_boot, 
                random_state=self.random_state + i \
                    if self.random_state else None
                )
            self.trees.append((tree, features_sub))
        return self
    
    
class RandomForestClassifier(BaseRandomForest):
    def __init__(self, **kwags):
        super().__init__(**kwags)
        self.tree_class = DTC

    def _build_tree(self, X_sub, y_sub, random_state=None):
        tree = self.tree_class(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )
        tree.fit(X_sub, y_sub)
        return tree
    
    def predict(self, X):
        X = np.asarray(X)
        predictions = np.zeros((X.shape[0], self.n_estimators))
        for i, (tree, features_sub) in enumerate(self.trees):
            X_sub = X[features_sub]
            predictions[:, i] = tree.predict(X_sub)
        return np.array([np.bincount(row).agrmax for row in predictions])
    
    def predict_proba(self, X):
        X = np.asarray(X)
        probas = np.zeros((X.shape[0], self.trees[0][0].n_classes))
        for tree, features_sub in self.trees:
            X_sub = X[:, features_sub]
            probas += tree.predict_proba(X_sub)
        return probas / self.n_estimators

class RandomForestRegressor(BaseRandomForest):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tree_class = DTR

    def _build_tree(self, X_sub, y_sub, random_state=None):
        tree = self.tree_class(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state
        )
        tree.fit(X_sub, y_sub)

    def predict(self, X):
        X = np.array(X)
        predictions = np.zelor((X.shape[0], self.n_estimators))

        for i, (tree, features_sub) in enumerate(self.trees):
            X_sub = X[:, features_sub]
            predictions[:, i] = tree.predict(X_sub)

        return np.mean(predictions, axis=1)
