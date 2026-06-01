"""
价格预测模块 - 增强版Spot实例套利量化模型

提供多种价格预测模型：
- RandomForest（随机森林）
- XGBoost（梯度提升）
- LSTM神经网络（深度学习）
- 模型集成（Ensemble）
- 自动模型选择
"""

import pickle
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from loguru import logger

# 尝试导入可选依赖
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("xgboost未安装，XGBoost模型不可用")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except (ImportError, OSError) as e:
    TORCH_AVAILABLE = False
    logger.warning(f"torch不可用: {e}")

from config import ConfigManager, get_config_manager, PricePredictionConfig


@dataclass
class PredictionResult:
    """预测结果"""
    timestamps: List[datetime]
    predictions: np.ndarray
    confidence_intervals: Optional[Tuple[np.ndarray, np.ndarray]] = None
    model_name: str = ""
    metrics: Optional[Dict[str, float]] = None


@dataclass
class ModelMetrics:
    """模型评估指标"""
    mse: float
    rmse: float
    mae: float
    mape: float
    r2: float
    training_time: float


class FeatureEngineer:
    """
    特征工程类
    
    从原始价格数据中提取特征。
    """
    
    def __init__(self, lookback_window: int = 168):
        self.lookback_window = lookback_window
        self.scaler = StandardScaler()
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        创建特征
        
        Args:
            df: 原始价格数据DataFrame
            
        Returns:
            包含特征的DataFrame
        """
        df = df.copy()
        df = df.sort_values('timestamp')
        
        # 时间特征
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # 周期性编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # 滞后特征
        for lag in [1, 3, 6, 12, 24]:
            df[f'lag_{lag}h'] = df['spot_price'].shift(lag)
        
        # 滚动统计特征
        for window in [6, 12, 24, 48]:
            df[f'rolling_mean_{window}h'] = df['spot_price'].rolling(window=window).mean()
            df[f'rolling_std_{window}h'] = df['spot_price'].rolling(window=window).std()
            df[f'rolling_min_{window}h'] = df['spot_price'].rolling(window=window).min()
            df[f'rolling_max_{window}h'] = df['spot_price'].rolling(window=window).max()
        
        # 价格变化率
        df['price_change_1h'] = df['spot_price'].pct_change(1)
        df['price_change_6h'] = df['spot_price'].pct_change(6)
        df['price_change_24h'] = df['spot_price'].pct_change(24)
        
        # 价格趋势
        df['trend_6h'] = (df['spot_price'] > df['spot_price'].shift(6)).astype(int)
        df['trend_24h'] = (df['spot_price'] > df['spot_price'].shift(24)).astype(int)
        
        # 与按需价格的比率
        df['price_ratio'] = df['spot_price'] / df['on_demand_price']
        
        # 删除NaN值
        df = df.dropna()
        
        return df
    
    def prepare_training_data(self, df: pd.DataFrame, target_col: str = 'spot_price',
                             feature_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备训练数据
        
        Args:
            df: 特征DataFrame
            target_col: 目标列名
            feature_cols: 特征列名列表，None表示自动选择
            
        Returns:
            (特征数组, 目标数组)
        """
        if feature_cols is None:
            # 自动选择数值特征
            exclude_cols = ['timestamp', 'provider', 'region', 'instance_type', 
                           'availability_zone', target_col]
            feature_cols = [col for col in df.columns if col not in exclude_cols]
            feature_cols = [col for col in feature_cols if df[col].dtype in ['float64', 'int64', 'float32', 'int32']]
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        return X, y, feature_cols


class BasePriceModel(ABC):
    """价格预测模型基类"""
    
    def __init__(self, name: str, config: PricePredictionConfig):
        self.name = name
        self.config = config
        self.is_trained = False
        self.metrics: Optional[ModelMetrics] = None
    
    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """训练模型"""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        pass
    
    @abstractmethod
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
        """评估模型"""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """保存模型"""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """加载模型"""
        pass


class RandomForestModel(BasePriceModel):
    """随机森林价格预测模型"""
    
    def __init__(self, config: PricePredictionConfig):
        super().__init__("RandomForest", config)
        self.model = RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """训练随机森林模型"""
        logger.info(f"开始训练 {self.name} 模型...")
        import time
        start_time = time.time()
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        training_time = time.time() - start_time
        logger.info(f"{self.name} 模型训练完成，耗时 {training_time:.2f} 秒")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测价格"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
        """评估模型性能"""
        predictions = self.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        r2 = r2_score(y_test, predictions)
        
        self.metrics = ModelMetrics(
            mse=mse, rmse=rmse, mae=mae, mape=mape, r2=r2,
            training_time=0  # 在train方法中设置
        )
        
        return self.metrics
    
    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """获取特征重要性"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        return dict(zip(feature_names, importance))
    
    def save(self, path: str) -> None:
        """保存模型"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'config': self.config
            }, f)
        logger.info(f"模型已保存到 {path}")
    
    def load(self, path: str) -> None:
        """加载模型"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
        self.is_trained = True
        logger.info(f"模型已从 {path} 加载")


class XGBoostModel(BasePriceModel):
    """XGBoost价格预测模型"""
    
    def __init__(self, config: PricePredictionConfig):
        super().__init__("XGBoost", config)
        
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost未安装")
        
        self.model = xgb.XGBRegressor(
            n_estimators=config.xgb_n_estimators,
            max_depth=config.xgb_max_depth,
            learning_rate=config.xgb_learning_rate,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """训练XGBoost模型"""
        logger.info(f"开始训练 {self.name} 模型...")
        import time
        start_time = time.time()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        training_time = time.time() - start_time
        logger.info(f"{self.name} 模型训练完成，耗时 {training_time:.2f} 秒")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测价格"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
        """评估模型性能"""
        predictions = self.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        r2 = r2_score(y_test, predictions)
        
        self.metrics = ModelMetrics(
            mse=mse, rmse=rmse, mae=mae, mape=mape, r2=r2,
            training_time=0
        )
        
        return self.metrics
    
    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """获取特征重要性"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        return dict(zip(feature_names, importance))
    
    def save(self, path: str) -> None:
        """保存模型"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path)
        # 单独保存scaler
        scaler_path = path + '.scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        logger.info(f"模型已保存到 {path}")
    
    def load(self, path: str) -> None:
        """加载模型"""
        self.model.load_model(path)
        scaler_path = path + '.scaler.pkl'
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        self.is_trained = True
        logger.info(f"模型已从 {path} 加载")


if TORCH_AVAILABLE:
    class LSTMDataset(Dataset):
        """LSTM数据集"""
        
        def __init__(self, X: np.ndarray, y: np.ndarray, seq_length: int):
            self.X = torch.FloatTensor(X)
            self.y = torch.FloatTensor(y)
            self.seq_length = seq_length
        
        def __len__(self):
            return len(self.X) - self.seq_length
        
        def __getitem__(self, idx):
            return (self.X[idx:idx+self.seq_length], 
                    self.y[idx+self.seq_length-1])
    
    
    class LSTMModel(nn.Module):
        """LSTM神经网络模型"""
        
        def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                     output_size: int = 1, dropout: float = 0.2):
            super(LSTMModel, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0
            )
            
            self.fc = nn.Linear(hidden_size, output_size)
        
        def forward(self, x):
            # 初始化隐藏状态
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            
            # LSTM前向传播
            out, _ = self.lstm(x, (h0, c0))
            
            # 取最后一个时间步的输出
            out = self.fc(out[:, -1, :])
            return out
    
    
    class LSTMPriceModel(BasePriceModel):
        """LSTM价格预测模型"""
        
        def __init__(self, config: PricePredictionConfig, input_size: int = 30):
            super().__init__("LSTM", config)
            
            if not TORCH_AVAILABLE:
                raise ImportError("torch未安装")
            
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.input_size = input_size
            self.seq_length = config.lookback_window // 24  # 使用7天的序列
            
            self.model = LSTMModel(
                input_size=input_size,
                hidden_size=config.lstm_hidden_size,
                num_layers=config.lstm_num_layers,
                dropout=config.lstm_dropout
            ).to(self.device)
            
            self.scaler_X = StandardScaler()
            self.scaler_y = StandardScaler()
            
            self.epochs = config.lstm_epochs
            self.batch_size = config.lstm_batch_size
        
        def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
            """训练LSTM模型"""
            logger.info(f"开始训练 {self.name} 模型...")
            import time
            start_time = time.time()
            
            # 标准化
            X_train_scaled = self.scaler_X.fit_transform(X_train)
            y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
            
            # 创建数据集
            dataset = LSTMDataset(X_train_scaled, y_train_scaled, self.seq_length)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            # 损失函数和优化器
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
            
            # 训练循环
            self.model.train()
            for epoch in range(self.epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(dataloader)
                scheduler.step(avg_loss)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{self.epochs}], Loss: {avg_loss:.6f}")
            
            self.is_trained = True
            training_time = time.time() - start_time
            logger.info(f"{self.name} 模型训练完成，耗时 {training_time:.2f} 秒")
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            """预测价格"""
            if not self.is_trained:
                raise ValueError("模型尚未训练")
            
            self.model.eval()
            X_scaled = self.scaler_X.transform(X)
            
            predictions = []
            with torch.no_grad():
                for i in range(len(X) - self.seq_length + 1):
                    seq = X_scaled[i:i+self.seq_length]
                    seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(self.device)
                    pred = self.model(seq_tensor).cpu().numpy()
                    predictions.append(pred[0, 0])
            
            # 反标准化
            predictions = np.array(predictions).reshape(-1, 1)
            predictions = self.scaler_y.inverse_transform(predictions).flatten()
            
            # 补齐前面的预测值
            padding = np.full(self.seq_length - 1, predictions[0])
            predictions = np.concatenate([padding, predictions])
            
            return predictions
        
        def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
            """评估模型性能"""
            predictions = self.predict(X_test)
            # 对齐长度
            y_test_aligned = y_test[-len(predictions):]
            
            mse = mean_squared_error(y_test_aligned, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test_aligned, predictions)
            mape = np.mean(np.abs((y_test_aligned - predictions) / y_test_aligned)) * 100
            r2 = r2_score(y_test_aligned, predictions)
            
            self.metrics = ModelMetrics(
                mse=mse, rmse=rmse, mae=mae, mape=mape, r2=r2,
                training_time=0
            )
            
            return self.metrics
        
        def save(self, path: str) -> None:
            """保存模型"""
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler_X': self.scaler_X,
                'scaler_y': self.scaler_y,
                'config': self.config
            }, path)
            logger.info(f"模型已保存到 {path}")
        
        def load(self, path: str) -> None:
            """加载模型"""
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.scaler_X = checkpoint['scaler_X']
            self.scaler_y = checkpoint['scaler_y']
            self.is_trained = True
            logger.info(f"模型已从 {path} 加载")

else:
    # 占位符类
    class LSTMPriceModel(BasePriceModel):
        def __init__(self, config: PricePredictionConfig, input_size: int = 30):
            raise ImportError("torch未安装，LSTM模型不可用")
        
        def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
            pass
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.array([])
        
        def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
            return ModelMetrics(0, 0, 0, 0, 0, 0)
        
        def save(self, path: str) -> None:
            pass
        
        def load(self, path: str) -> None:
            pass


class EnsembleModel(BasePriceModel):
    """
    集成模型
    
    组合多个模型的预测结果。
    """
    
    def __init__(self, config: PricePredictionConfig, models: Optional[List[BasePriceModel]] = None):
        super().__init__("Ensemble", config)
        self.models = models or []
        self.weights: Optional[np.ndarray] = None
        self.method = config.ensemble_method  # weighted_average, voting, stacking
    
    def add_model(self, model: BasePriceModel, weight: float = 1.0) -> None:
        """添加子模型"""
        self.models.append(model)
        if self.weights is None:
            self.weights = np.array([weight])
        else:
            self.weights = np.append(self.weights, weight)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """训练所有子模型"""
        logger.info(f"开始训练 {self.name} 模型（{len(self.models)}个子模型）...")
        
        for model in self.models:
            if not model.is_trained:
                model.train(X_train, y_train)
        
        # 归一化权重
        if self.weights is not None:
            self.weights = self.weights / self.weights.sum()
        
        self.is_trained = True
        logger.info(f"{self.name} 模型训练完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """集成预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = np.array([model.predict(X) for model in self.models])
        
        if self.method == 'weighted_average':
            return np.average(predictions, axis=0, weights=self.weights)
        elif self.method == 'voting':
            return np.mean(predictions, axis=0)
        else:
            return np.mean(predictions, axis=0)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
        """评估集成模型"""
        predictions = self.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        r2 = r2_score(y_test, predictions)
        
        self.metrics = ModelMetrics(
            mse=mse, rmse=rmse, mae=mae, mape=mape, r2=r2,
            training_time=0
        )
        
        return self.metrics
    
    def save(self, path: str) -> None:
        """保存所有子模型"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        for i, model in enumerate(self.models):
            model_path = f"{path}_model_{i}.pkl"
            model.save(model_path)
        
        # 保存权重和配置
        meta = {
            'weights': self.weights.tolist() if self.weights is not None else None,
            'method': self.method,
            'model_count': len(self.models)
        }
        with open(f"{path}_meta.json", 'w') as f:
            json.dump(meta, f)
        
        logger.info(f"集成模型已保存到 {path}")
    
    def load(self, path: str) -> None:
        """加载所有子模型"""
        # 加载元数据
        with open(f"{path}_meta.json", 'r') as f:
            meta = json.load(f)
        
        self.weights = np.array(meta['weights']) if meta['weights'] else None
        self.method = meta['method']
        
        # 加载子模型
        for i in range(meta['model_count']):
            model_path = f"{path}_model_{i}.pkl"
            # 根据文件扩展名判断模型类型
            if model_path.endswith('.pkl'):
                # 可能是RandomForest或XGBoost
                pass
        
        self.is_trained = True
        logger.info(f"集成模型已从 {path} 加载")


class PricePredictor:
    """
    价格预测器
    
    统一管理多个预测模型，提供训练和预测接口。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().strategy.price_prediction
        self.feature_engineer = FeatureEngineer(self.config.lookback_window)
        self.models: Dict[str, BasePriceModel] = {}
        self.best_model: Optional[str] = None
        self.feature_names: Optional[List[str]] = None
    
    def create_models(self, input_size: int = 30) -> None:
        """创建所有配置的模型"""
        for model_name in self.config.models:
            try:
                if model_name == 'random_forest':
                    self.models['random_forest'] = RandomForestModel(self.config)
                elif model_name == 'xgboost' and XGBOOST_AVAILABLE:
                    self.models['xgboost'] = XGBoostModel(self.config)
                elif model_name == 'lstm' and TORCH_AVAILABLE:
                    self.models['lstm'] = LSTMPriceModel(self.config, input_size)
                else:
                    logger.warning(f"模型 {model_name} 不可用，已跳过")
            except Exception as e:
                logger.error(f"创建模型 {model_name} 失败: {e}")
    
    def prepare_data(self, df: pd.DataFrame, validation_split: Optional[float] = None) -> Tuple:
        """
        准备训练和测试数据
        
        Args:
            df: 原始价格数据
            validation_split: 验证集比例，None则使用配置值
            
        Returns:
            (X_train, X_test, y_train, y_test, feature_names)
        """
        # 特征工程
        df_features = self.feature_engineer.create_features(df)
        
        # 准备数据
        X, y, feature_names = self.feature_engineer.prepare_training_data(df_features)
        self.feature_names = feature_names
        
        # 划分训练集和测试集
        split_ratio = validation_split or self.config.validation_split
        split_idx = int(len(X) * (1 - split_ratio))
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test, feature_names
    
    def train(self, df: pd.DataFrame, auto_select: Optional[bool] = None) -> Dict[str, ModelMetrics]:
        """
        训练所有模型
        
        Args:
            df: 训练数据
            auto_select: 是否自动选择最佳模型
            
        Returns:
            各模型的评估指标
        """
        # 准备数据
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data(df)
        
        # 创建模型
        if not self.models:
            self.create_models(input_size=len(feature_names))
        
        # 训练并评估每个模型
        results = {}
        best_r2 = -float('inf')
        
        for name, model in self.models.items():
            try:
                logger.info(f"训练模型: {name}")
                model.train(X_train, y_train)
                metrics = model.evaluate(X_test, y_test)
                results[name] = metrics
                
                logger.info(f"{name} - RMSE: {metrics.rmse:.4f}, MAE: {metrics.mae:.4f}, "
                           f"MAPE: {metrics.mape:.2f}%, R2: {metrics.r2:.4f}")
                
                # 选择最佳模型
                if auto_select or (auto_select is None and self.config.auto_select):
                    if metrics.r2 > best_r2:
                        best_r2 = metrics.r2
                        self.best_model = name
            
            except Exception as e:
                logger.error(f"训练模型 {name} 失败: {e}")
        
        if self.best_model:
            logger.info(f"最佳模型: {self.best_model} (R2={best_r2:.4f})")
        
        return results
    
    def predict(self, df: pd.DataFrame, model_name: Optional[str] = None,
               forecast_horizon: Optional[int] = None) -> PredictionResult:
        """
        预测未来价格
        
        Args:
            df: 历史价格数据
            model_name: 使用的模型名称，None则使用最佳模型
            forecast_horizon: 预测时间范围（小时）
            
        Returns:
            预测结果
        """
        if not self.models:
            raise ValueError("没有可用的模型，请先训练")
        
        # 选择模型
        name = model_name or self.best_model
        if name is None:
            name = list(self.models.keys())[0]
        
        model = self.models.get(name)
        if model is None:
            raise ValueError(f"模型 {name} 不存在")
        
        # 特征工程
        df_features = self.feature_engineer.create_features(df)
        X, _, _ = self.feature_engineer.prepare_training_data(df_features, self.feature_names)
        
        # 预测
        predictions = model.predict(X)
        
        # 生成未来时间戳
        horizon = forecast_horizon or self.config.forecast_horizon
        last_timestamp = df['timestamp'].iloc[-1]
        future_timestamps = [last_timestamp + timedelta(hours=i) for i in range(1, horizon + 1)]
        
        # 简单扩展预测（使用最后一个预测值）
        future_predictions = np.full(horizon, predictions[-1])
        
        return PredictionResult(
            timestamps=future_timestamps,
            predictions=future_predictions,
            model_name=name
        )
    
    def create_ensemble(self, model_names: Optional[List[str]] = None,
                       weights: Optional[List[float]] = None) -> EnsembleModel:
        """
        创建集成模型
        
        Args:
            model_names: 要集成的模型名称列表
            weights: 模型权重列表
            
        Returns:
            集成模型
        """
        names = model_names or list(self.models.keys())
        ensemble = EnsembleModel(self.config)
        
        for i, name in enumerate(names):
            if name in self.models:
                weight = weights[i] if weights and i < len(weights) else 1.0
                ensemble.add_model(self.models[name], weight)
        
        self.models['ensemble'] = ensemble
        return ensemble
    
    def save_models(self, path: str) -> None:
        """保存所有模型"""
        Path(path).mkdir(parents=True, exist_ok=True)
        
        for name, model in self.models.items():
            model_path = f"{path}/{name}_model"
            model.save(model_path)
        
        # 保存配置和元数据
        meta = {
            'best_model': self.best_model,
            'feature_names': self.feature_names,
            'config': {
                'models': self.config.models,
                'ensemble_method': self.config.ensemble_method
            }
        }
        with open(f"{path}/meta.json", 'w') as f:
            json.dump(meta, f)
        
        logger.info(f"所有模型已保存到 {path}")
    
    def load_models(self, path: str) -> None:
        """加载所有模型"""
        # 加载元数据
        with open(f"{path}/meta.json", 'r') as f:
            meta = json.load(f)
        
        self.best_model = meta['best_model']
        self.feature_names = meta['feature_names']
        
        # 加载模型
        for model_name in meta['config']['models']:
            model_path = f"{path}/{model_name}_model"
            
            try:
                if model_name == 'random_forest':
                    model = RandomForestModel(self.config)
                    model.load(model_path)
                    self.models[model_name] = model
                elif model_name == 'xgboost' and XGBOOST_AVAILABLE:
                    model = XGBoostModel(self.config)
                    model.load(model_path)
                    self.models[model_name] = model
                elif model_name == 'lstm' and TORCH_AVAILABLE:
                    model = LSTMPriceModel(self.config, len(self.feature_names))
                    model.load(model_path)
                    self.models[model_name] = model
            except Exception as e:
                logger.error(f"加载模型 {model_name} 失败: {e}")
        
        logger.info(f"模型已从 {path} 加载")
    
    def get_feature_importance(self, model_name: Optional[str] = None) -> Optional[Dict[str, float]]:
        """获取特征重要性"""
        name = model_name or self.best_model or 'random_forest'
        
        if name not in self.models:
            return None
        
        model = self.models[name]
        if hasattr(model, 'get_feature_importance'):
            return model.get_feature_importance(self.feature_names or [])
        
        return None


if __name__ == "__main__":
    # 测试价格预测模块
    from data_collector import DataCollector, CloudProvider
    from datetime import datetime, timedelta
    
    # 生成测试数据
    collector = DataCollector()
    end_time = datetime.now()
    start_time = end_time - timedelta(days=30)
    
    prices, _ = collector.collect_spot_prices(
        CloudProvider.AWS, "us-east-1", "m5.large", start_time, end_time
    )
    
    # 转换为DataFrame
    df = pd.DataFrame([{
        'timestamp': p.timestamp,
        'spot_price': p.spot_price,
        'on_demand_price': p.on_demand_price
    } for p in prices])
    
    print(f"\n测试数据: {len(df)} 条记录")
    print(df.head())
    
    # 创建预测器
    predictor = PricePredictor()
    
    # 训练模型
    print("\n=== 训练模型 ===")
    results = predictor.train(df, auto_select=True)
    
    # 输出结果
    print("\n=== 模型评估结果 ===")
    for name, metrics in results.items():
        print(f"{name}: RMSE={metrics.rmse:.4f}, MAE={metrics.mae:.4f}, "
              f"MAPE={metrics.mape:.2f}%, R2={metrics.r2:.4f}")
    
    # 预测
    print("\n=== 预测未来24小时价格 ===")
    prediction = predictor.predict(df, forecast_horizon=24)
    print(f"使用模型: {prediction.model_name}")
    print(f"预测时间范围: {prediction.timestamps[0]} 到 {prediction.timestamps[-1]}")
    print(f"预测价格范围: ${prediction.predictions.min():.4f} - ${prediction.predictions.max():.4f}")
    
    # 特征重要性
    importance = predictor.get_feature_importance()
    if importance:
        print("\n=== 特征重要性（Top 10） ===")
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, imp in sorted_importance[:10]:
            print(f"  {feature}: {imp:.4f}")
