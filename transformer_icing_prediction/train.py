# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

from models.ceemdan_sp import CEEMDAN_SpectralClustering
from models.transformer_model import ImprovedTransformer
from models.baseline_models import LSTMModel, SimpleTransformer
from utils.metrics import calculate_metrics
from config import config


class IcingPredictionTrainer:
    """训练器类，复现论文Section 4的实验设置"""

    def __init__(self):
        self.config = config
        self.device = torch.device(self.config.DEVICE)
        print(f"使用设备: {self.device}")

    def load_and_prepare_data(self):
        """加载和准备数据"""
        print("📥 加载数据...")
        df = pd.read_csv(self.config.DATA_PATH, index_col='datetime', parse_dates=True)

        # 选择特征和目标
        features = df[self.config.FEATURE_COLUMNS].values
        target = df[self.config.TARGET_COLUMN].values.reshape(-1, 1)

        # 标准化
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        features_scaled = self.feature_scaler.fit_transform(features)
        target_scaled = self.target_scaler.fit_transform(target)

        # 创建时间序列样本
        X, y = self.create_sequences(features_scaled, target_scaled)

        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=1 - self.config.TRAIN_RATIO, shuffle=False
        )

        print(f"数据形状: X_train={X_train.shape}, X_test={X_test.shape}")

        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test).to(self.device)

        return (X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)

    def create_sequences(self, features, target):
        """创建时间序列样本"""
        X, y = [], []

        for i in range(len(features) - self.config.SEQ_LENGTH - self.config.PREDICT_LENGTH + 1):
            X.append(features[i:i + self.config.SEQ_LENGTH])
            y.append(target[i + self.config.SEQ_LENGTH:i + self.config.SEQ_LENGTH + self.config.PREDICT_LENGTH])

        return np.array(X), np.array(y)

    def apply_ceemdan_sp_features(self, X):
        """应用CEEMDAN+谱聚类特征提取"""
        print("🔧 应用CEEMDAN+谱聚类特征提取...")

        # 重塑数据用于特征提取
        batch_size, seq_len, num_features = X.shape
        X_reshaped = X.reshape(-1, num_features)

        # 转换为DataFrame
        df_features = pd.DataFrame(
            X_reshaped.cpu().numpy(),
            columns=[f'feature_{i}' for i in range(num_features)]
        )

        # 初始化CEEMDAN+谱聚类
        ceemdan_sp = CEEMDAN_SpectralClustering(
            max_imf=self.config.CEEMDAN_MAX_IMF,
            n_clusters=self.config.SPECTRAL_CLUSTERS,
            noise_scale=self.config.CEEMDAN_NOISE_SCALE,
            ensemble_size=self.config.CEEMDAN_ENSEMBLE_SIZE
        )

        # 提取特征
        feature_results = ceemdan_sp.extract_features(df_features)

        # 使用聚类特征替换原始特征
        cluster_features = feature_results['cluster_features']

        # 重塑回原始形状
        X_features = cluster_features.reshape(batch_size, seq_len, -1)

        return torch.FloatTensor(X_features).to(self.device)

    def train_model(self, model, X_train, y_train, X_val, y_val, model_name="Transformer"):
        """训练模型"""
        print(f"🚀 开始训练 {model_name} 模型...")

        # 数据加载器
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.config.BATCH_SIZE, shuffle=True)

        # 损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config.LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

        # 早停
        best_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []

        for epoch in range(self.config.NUM_EPOCHS):
            # 训练阶段
            model.train()
            train_loss = 0.0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()

                # 前向传播
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

                # 反向传播
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # 验证阶段
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val)
                val_loss = criterion(val_outputs, y_val).item()
                val_losses.append(val_loss)

            # 学习率调整
            scheduler.step(val_loss)

            # 早停检查
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), f"{self.config.MODEL_SAVE_PATH}_{model_name}_best.pth")
            else:
                patience_counter += 1

            # 打印进度
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{self.config.NUM_EPOCHS}], '
                      f'Train Loss: {avg_train_loss:.6f}, '
                      f'Val Loss: {val_loss:.6f}, '
                      f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

            # 检查早停
            if patience_counter >= self.config.PATIENCE:
                print(f'⚠️ 早停在第 {epoch + 1} 轮')
                break

        # 加载最佳模型
        model.load_state_dict(torch.load(f"{self.config.MODEL_SAVE_PATH}_{model_name}_best.pth"))

        return model, train_losses, val_losses

    def evaluate_models(self):
        """评估所有模型，复现论文Section 4的对比实验"""
        print("=" * 60)
        print("开始模型评估（复现论文Section 4）")
        print("=" * 60)

        # 加载数据
        X_train, y_train, X_test, y_test = self.load_and_prepare_data()

        # 划分验证集
        val_size = int(0.1 * len(X_train))
        X_train_final = X_train[val_size:]
        y_train_final = y_train[val_size:]
        X_val = X_train[:val_size]
        y_val = y_train[:val_size]

        # 定义对比模型（对应论文中的三个基准模型）
        models = {
            # 1. CEEMDAN-LSTM（论文基准模型1）
            "CEEMDAN-LSTM": LSTMModel(
                input_dim=len(self.config.FEATURE_COLUMNS),
                hidden_dim=64,
                num_layers=2,
                output_dim=self.config.PREDICT_LENGTH
            ).to(self.device),

            # 2. CEEMDAN-SP-LSTM（论文基准模型2）
            "CEEMDAN-SP-LSTM": LSTMModel(
                input_dim=self.config.SPECTRAL_CLUSTERS * len(self.config.FEATURE_COLUMNS),
                hidden_dim=64,
                num_layers=2,
                output_dim=self.config.PREDICT_LENGTH
            ).to(self.device),

            # 3. CEEMDAN-SP-Transformer（论文基准模型3）
            "CEEMDAN-SP-Transformer": SimpleTransformer(
                input_dim=self.config.SPECTRAL_CLUSTERS * len(self.config.FEATURE_COLUMNS),
                d_model=64,
                nhead=8,
                num_layers=2,
                seq_len=self.config.SEQ_LENGTH
            ).to(self.device),

            # 4. 本文提出的模型
            "Proposed (CEEMDAN-SP-ImprovedTransformer)": ImprovedTransformer(
                input_dim=self.config.SPECTRAL_CLUSTERS * len(self.config.FEATURE_COLUMNS),
                d_model=self.config.TRANSFORMER_D_MODEL,
                nhead=self.config.TRANSFORMER_NHEAD,
                num_layers=self.config.TRANSFORMER_NUM_LAYERS,
                dim_feedforward=self.config.TRANSFORMER_DIM_FF,
                dropout=self.config.TRANSFORMER_DROPOUT,
                seq_len=self.config.SEQ_LENGTH,
                num_variables=self.config.SPECTRAL_CLUSTERS * len(self.config.FEATURE_COLUMNS)
            ).to(self.device)
        }

        # 为需要使用CEEMDAN-SP特征的模型提取特征
        X_train_features = {}
        X_val_features = {}
        X_test_features = {}

        # 原始特征（用于CEEMDAN-LSTM）
        X_train_features["CEEMDAN-LSTM"] = X_train_final
        X_val_features["CEEMDAN-LSTM"] = X_val
        X_test_features["CEEMDAN-LSTM"] = X_test

        # CEEMDAN-SP特征（用于其他三个模型）
        ceemdan_sp_features_train = self.apply_ceemdan_sp_features(X_train_final)
        ceemdan_sp_features_val = self.apply_ceemdan_sp_features(X_val)
        ceemdan_sp_features_test = self.apply_ceemdan_sp_features(X_test)

        for model_name in ["CEEMDAN-SP-LSTM", "CEEMDAN-SP-Transformer", "Proposed (CEEMDAN-SP-ImprovedTransformer)"]:
            X_train_features[model_name] = ceemdan_sp_features_train
            X_val_features[model_name] = ceemdan_sp_features_val
            X_test_features[model_name] = ceemdan_sp_features_test

        # 训练和评估每个模型
        results = {}

        for model_name, model in models.items():
            print(f"\n{'=' * 40}")
            print(f"处理模型: {model_name}")
            print('=' * 40)

            # 训练模型
            trained_model, train_loss, val_loss = self.train_model(
                model,
                X_train_features[model_name],
                y_train_final,
                X_val_features[model_name],
                y_val,
                model_name=model_name.replace(" ", "_")
            )

            # 在测试集上评估
            trained_model.eval()
            with torch.no_grad():
                predictions = trained_model(X_test_features[model_name])
                predictions = predictions.cpu().numpy()
                targets = y_test.cpu().numpy()

            # 反标准化
            predictions_original = self.target_scaler.inverse_transform(predictions.reshape(-1, 1))
            targets_original = self.target_scaler.inverse_transform(targets.reshape(-1, 1))

            # 计算指标
            metrics = calculate_metrics(targets_original, predictions_original)

            results[model_name] = {
                'model': trained_model,
                'predictions': predictions_original,
                'targets': targets_original,
                'metrics': metrics,
                'train_loss': train_loss,
                'val_loss': val_loss
            }

            print(f"✅ {model_name} 评估完成")
            print(f"   MSE: {metrics['mse']:.4f}")
            print(f"   RMSE: {metrics['rmse']:.4f}")
            print(f"   MAE: {metrics['mae']:.4f}")

        return results

    def plot_results(self, results):
        """绘制结果，复现论文Figure 8-10"""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 预测对比图（对应论文Figure 8）
        ax1 = axes[0, 0]
        model_names = list(results.keys())

        # 取前100个测试样本
        for i, model_name in enumerate(model_names):
            targets = results[model_name]['targets'][:100]
            predictions = results[model_name]['predictions'][:100]

            ax1.plot(targets, label=f'{model_name} (True)', alpha=0.7 if i == 0 else 0.3)
            ax1.plot(predictions, '--', label=f'{model_name} (Pred)', alpha=0.7)

        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Ice Thickness (mm)')
        ax1.set_title('Comparison of Different Models (Figure 8 in Paper)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 损失曲线图（对应论文Figure 9）
        ax2 = axes[0, 1]
        for model_name in model_names:
            val_loss = results[model_name]['val_loss']
            ax2.plot(val_loss, label=model_name)

        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Validation Loss')
        ax2.set_title('Convergence Comparison (Figure 9 in Paper)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')

        # 3. 指标对比图（对应论文Figure 10）
        ax3 = axes[1, 0]
        metrics_data = []
        for model_name in model_names:
            metrics = results[model_name]['metrics']
            metrics_data.append([metrics['mse'], metrics['rmse'], metrics['mae']])

        metrics_data = np.array(metrics_data)
        x = np.arange(len(model_names))
        width = 0.25

        ax3.bar(x - width, metrics_data[:, 0], width, label='MSE', alpha=0.7)
        ax3.bar(x, metrics_data[:, 1], width, label='RMSE', alpha=0.7)
        ax3.bar(x + width, metrics_data[:, 2], width, label='MAE', alpha=0.7)

        ax3.set_xlabel('Models')
        ax3.set_ylabel('Error Values')
        ax3.set_title('Metric Comparison (Figure 10 in Paper)')
        ax3.set_xticks(x)
        ax3.set_xticklabels([name[:15] + '...' if len(name) > 15 else name for name in model_names], rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. 误差分布图
        ax4 = axes[1, 1]
        errors = []
        labels = []
        for model_name in model_names:
            targets = results[model_name]['targets']
            predictions = results[model_name]['predictions']
            error = np.abs(targets - predictions).flatten()
            errors.append(error)
            labels.append(model_name[:10] + '...' if len(model_name) > 10 else model_name)

        ax4.boxplot(errors, labels=labels)
        ax4.set_xlabel('Models')
        ax4.set_ylabel('Absolute Error (mm)')
        ax4.set_title('Error Distribution Comparison')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.config.RESULTS_SAVE_PATH}/comparison_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 保存结果到CSV
        results_df = pd.DataFrame({
            'Model': model_names,
            'MSE': [results[m]['metrics']['mse'] for m in model_names],
            'RMSE': [results[m]['metrics']['rmse'] for m in model_names],
            'MAE': [results[m]['metrics']['mae'] for m in model_names],
            'R2': [results[m]['metrics']['r2'] for m in model_names]
        })

        results_df.to_csv(f'{self.config.RESULTS_SAVE_PATH}/model_comparison.csv', index=False)
        print(f"\n📊 结果已保存到 {self.config.RESULTS_SAVE_PATH}/")


# 主程序
if __name__ == "__main__":
    trainer = IcingPredictionTrainer()
    results = trainer.evaluate_models()
    trainer.plot_results(results)