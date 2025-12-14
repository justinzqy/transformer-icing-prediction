# main.py
"""
主程序：运行完整的论文复现流程
"""
import os
import warnings

warnings.filterwarnings('ignore')


def setup_directories():
    """创建必要的目录"""
    directories = [
        'data/raw',
        'data/processed',
        'data/features',
        'models/saved',
        'results',
        'utils'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 创建目录: {directory}")

    print("✅ 目录结构创建完成")


def check_requirements():
    """检查依赖包"""
    required_packages = [
        ('torch', 'pytorch'),
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('sklearn', 'scikit-learn'),
        ('matplotlib', 'matplotlib'),
        ('PyEMD', 'EMD-signal')
    ]

    missing_packages = []

    for import_name, pip_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {import_name} 已安装")
        except ImportError:
            missing_packages.append(pip_name)
            print(f"❌ {import_name} 未安装")

    if missing_packages:
        print(f"\n⚠️ 请安装缺失的包:")
        print(f"pip install {' '.join(missing_packages)}")
        return False

    return True


def main():
    """主函数"""
    print("=" * 60)
    print("覆冰厚度预测模型 - 论文复现")
    print("=" * 60)

    # 1. 设置目录
    setup_directories()

    # 2. 检查依赖
    if not check_requirements():
        return

    # 3. 检查数据文件
    from config import config
    if not os.path.exists(config.DATA_PATH):
        print(f"\n❌ 数据文件不存在: {config.DATA_PATH}")
        print("请先运行数据准备脚本")
        return

    print(f"\n✅ 数据文件找到: {config.DATA_PATH}")

    # 4. 运行训练和评估
    print("\n" + "=" * 60)
    print("开始模型训练和评估...")
    print("=" * 60)

    try:
        from train import IcingPredictionTrainer

        trainer = IcingPredictionTrainer()
        results = trainer.evaluate_models()

        print("\n" + "=" * 60)
        print("🎉 论文复现完成！")
        print("=" * 60)
        print("\n📊 结果总结:")

        for model_name, result in results.items():
            metrics = result['metrics']
            print(f"\n{model_name}:")
            print(f"  MSE: {metrics['mse']:.4f}")
            print(f"  RMSE: {metrics['rmse']:.4f}")
            print(f"  MAE: {metrics['mae']:.4f}")
            print(f"  R²: {metrics['r2']:.4f}")

        print(f"\n📈 图表已保存到 results/ 目录")
        print(f"📝 详细结果已保存到 results/model_comparison.csv")

    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()