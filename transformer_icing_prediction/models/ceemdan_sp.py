# models/ceemdan_sp.py
import numpy as np
from PyEMD import CEEMDAN
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')


class CEEMDAN_SpectralClustering:
    """
    复现论文中的CEEMDAN+谱聚类特征提取方法
    对应论文Section 2: Data Preprocessing Scheme Based on Hybrid CEEMDAN and Spectral Clustering
    """

    def __init__(self, max_imf=10, n_clusters=3, noise_scale=0.2, ensemble_size=100):
        self.max_imf = max_imf
        self.n_clusters = n_clusters
        self.noise_scale = noise_scale
        self.ensemble_size = ensemble_size
        self.ceemdan = CEEMDAN()
        self.scaler = StandardScaler()

    def decompose(self, signal):
        """
        CEEMDAN分解
        对应论文公式(3)-(7)
        """
        # 设置CEEMDAN参数
        self.ceemdan.MAX_IMF = self.max_imf
        self.ceemdan.noise_scale = self.noise_scale
        self.ceemdan.ensemble_size = self.ensemble_size

        # 执行分解
        imfs = self.ceemdan(signal)

        return imfs

    def spectral_clustering_features(self, imfs_matrix):
        """
        谱聚类特征提取
        对应论文公式(8)-(9)和算法步骤
        """
        # 步骤1: 标准化数据
        imfs_scaled = self.scaler.fit_transform(imfs_matrix.T).T

        # 步骤2: 构建相似度矩阵（论文公式8）
        n_samples = imfs_scaled.shape[1]
        similarity_matrix = np.zeros((n_samples, n_samples))

        for i in range(n_samples):
            for j in range(n_samples):
                # 使用RBF核函数
                distance = np.linalg.norm(imfs_scaled[:, i] - imfs_scaled[:, j])
                similarity_matrix[i, j] = np.exp(-distance ** 2 / (2 * 1.0 ** 2))  # sigma=1.0

        # 步骤3: 构建度矩阵和拉普拉斯矩阵
        degree_matrix = np.diag(np.sum(similarity_matrix, axis=1))
        laplacian = degree_matrix - similarity_matrix

        # 步骤4: 计算特征值和特征向量
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)

        # 步骤5: 选择前k个最小特征值对应的特征向量
        k = min(self.n_clusters, len(eigenvalues))
        idx = np.argsort(eigenvalues)[:k]
        selected_eigenvectors = eigenvectors[:, idx]

        # 步骤6: 标准化特征向量（论文中的行标准化）
        row_norms = np.linalg.norm(selected_eigenvectors, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1  # 避免除零
        normalized_features = selected_eigenvectors / row_norms

        # 步骤7: 应用K-means聚类
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(normalized_features)

        # 步骤8: 构建聚类特征
        cluster_features = self._extract_cluster_features(imfs_scaled, cluster_labels)

        return cluster_features, cluster_labels, normalized_features

    def _extract_cluster_features(self, imfs, labels):
        """
        从每个聚类中提取特征
        """
        unique_labels = np.unique(labels)
        cluster_features = []

        for label in unique_labels:
            # 获取属于该聚类的所有样本
            cluster_indices = np.where(labels == label)[0]

            if len(cluster_indices) > 0:
                # 计算聚类的均值特征
                cluster_mean = np.mean(imfs[:, cluster_indices], axis=1)
                cluster_features.append(cluster_mean)

        return np.array(cluster_features).T

    def extract_features(self, time_series_data):
        """
        完整的特征提取流程
        对应论文Figure 2
        """
        print("🔧 开始CEEMDAN分解...")
        imfs_list = []

        # 对每个变量进行CEEMDAN分解
        for i, var_name in enumerate(time_series_data.columns):
            print(f"  分解变量 {i + 1}/{len(time_series_data.columns)}: {var_name}")
            signal = time_series_data[var_name].values

            # CEEMDAN分解
            imfs = self.decompose(signal)
            imfs_list.append(imfs)

        # 构建IMF矩阵
        n_imfs = min(len(imfs) for imfs in imfs_list)
        imfs_matrix = np.vstack([imfs[:n_imfs] for imfs in imfs_list])

        print(f"✅ CEEMDAN分解完成，得到 {imfs_matrix.shape[0]} 个IMF分量")

        print("🔧 开始谱聚类特征提取...")
        # 谱聚类
        features, labels, eigen_features = self.spectral_clustering_features(imfs_matrix)

        print(f"✅ 谱聚类完成，得到 {features.shape[1]} 个聚类特征")

        return {
            'imfs': imfs_matrix,
            'cluster_features': features,
            'cluster_labels': labels,
            'eigen_features': eigen_features
        }