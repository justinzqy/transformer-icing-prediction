# config.py
import torch


class Config:
    # 数据配置
    DATA_PATH = 'harbin_complete_data_2024_2025.csv'
    TIME_COLUMN = 'datetime'
    FEATURE_COLUMNS = ['temperature', 'humidity', 'wind_speed', 'wind_direction', 'pressure', 'precipitation']
    TARGET_COLUMN = 'ice_thickness'

    # 时间序列参数
    SEQ_LENGTH = 24 * 3  # 3天的数据（8个点/天 × 3天）
    PREDICT_LENGTH = 8  # 预测未来24小时（8个点）
    TRAIN_RATIO = 0.8

    # CEEMDAN参数
    CEEMDAN_MAX_IMF = 10
    CEEMDAN_NOISE_SCALE = 0.2
    CEEMDAN_ENSEMBLE_SIZE = 100

    # 谱聚类参数
    SPECTRAL_CLUSTERS = 3
    SPECTRAL_AFFINITY = 'rbf'
    SPECTRAL_GAMMA = 1.0

    # Transformer参数
    TRANSFORMER_D_MODEL = 64
    TRANSFORMER_NHEAD = 8
    TRANSFORMER_NUM_LAYERS = 3
    TRANSFORMER_DIM_FF = 256
    TRANSFORMER_DROPOUT = 0.1

    # 训练参数
    BATCH_SIZE = 32
    LEARNING_RATE = 0.0001
    NUM_EPOCHS = 100
    PATIENCE = 20  # 早停耐心值

    # 设备
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 路径
    MODEL_SAVE_PATH = 'models/saved/transformer_icing.pth'
    RESULTS_SAVE_PATH = 'results/'


config = Config()