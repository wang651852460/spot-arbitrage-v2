"""
测试TimescaleDB连接和数据采集
"""
import sys
sys.path.insert(0, 'src')

from data_collector_timescale import TimescaleDBCache, SpotPriceData, CloudProvider, InterruptionEvent
from config import ConfigManager
from datetime import datetime, timedelta
import time

print("=" * 60)
print("TimescaleDB 连接与功能测试")
print("=" * 60)

# 1. 加载配置
print("\n[1/6] 加载配置...")
config_manager = ConfigManager('config/default_config.yaml')
config = config_manager.get_config()

print(f"  TimescaleDB enabled: {config.database.timescale.enabled}")
print(f"  Host: {config.database.timescale.host}")
print(f"  Port: {config.database.timescale.port}")
print(f"  Database: {config.database.timescale.database}")
print(f"  User: {config.database.timescale.user}")

# 2. 初始化缓存
print("\n[2/6] 初始化TimescaleDB缓存...")
try:
    db_config = {
        'host': config.database.timescale.host,
        'port': config.database.timescale.port,
        'database': config.database.timescale.database,
        'user': config.database.timescale.user,
        'password': config.database.timescale.password,
    }
    cache = TimescaleDBCache(db_config=db_config, ttl_hours=1)

    if cache.use_timescale:
        print("  ✓ TimescaleDB连接成功!")
    else:
        print("  ✗ 回退到SQLite模式")
        sys.exit(1)
except Exception as e:
    print(f"  ✗ 连接失败: {e}")
    sys.exit(1)

# 3. 测试数据写入
print("\n[3/6] 测试数据写入...")
test_prices = []
base_time = datetime.now().replace(minute=0, second=0, microsecond=0)

for i in range(24):  # 24小时数据
    test_prices.append(SpotPriceData(
        timestamp=base_time - timedelta(hours=i),
        provider=CloudProvider.AWS,
        region='us-east-1',
        instance_type='m5.large',
        spot_price=0.04 + (i % 5) * 0.005,  # 模拟价格波动
        on_demand_price=0.096,
        availability_zone='us-east-1a'
    ))

start_time = datetime.now() - timedelta(days=1)
end_time = datetime.now()

try:
    cache.set_spot_prices('aws', 'us-east-1', 'm5.large', start_time, end_time, test_prices)
    print(f"  ✓ 成功写入 {len(test_prices)} 条价格记录")
except Exception as e:
    print(f"  ✗ 写入失败: {e}")
    cache.close()
    sys.exit(1)

# 4. 测试数据读取
print("\n[4/6] 测试数据读取...")
try:
    result = cache.get_spot_prices('aws', 'us-east-1', 'm5.large', start_time, end_time)
    if result:
        print(f"  ✓ 成功读取 {len(result)} 条记录")
        print(f"  最新价格: {result[0].spot_price} (节省 {result[0].savings_percent:.1f}%)")
        print(f"  最早价格: {result[-1].spot_price} (时间: {result[-1].timestamp})")
    else:
        print("  ✗ 未读取到数据")
except Exception as e:
    print(f"  ✗ 读取失败: {e}")

# 5. 测试连续聚合查询
print("\n[5/6] 测试连续聚合视图...")
try:
    df = cache.get_hourly_aggregates('aws', 'us-east-1', 'm5.large', start_time, end_time)
    if df is not None and not df.empty:
        print(f"  ✓ 聚合查询成功")
        print(f"  小时数: {len(df)}")
        print(f"  平均价格范围: {df['avg_price'].min():.4f} - {df['avg_price'].max():.4f}")
    else:
        print("  ! 聚合视图暂无数据（可能需要等待物化视图刷新）")
except Exception as e:
    print(f"  ✗ 聚合查询失败: {e}")

# 6. 存储统计
print("\n[6/6] 存储统计...")
try:
    stats = cache.get_storage_stats()
    print(f"  后端: {stats['backend']}")
    print(f"  TTL: {stats['ttl_hours']} 小时")
    if 'spot_prices_size' in stats:
        print(f"  Spot价格表大小: {stats['spot_prices_size']}")
    if 'spot_prices_chunks' in stats:
        print(f"  Chunk数量: {stats['spot_prices_chunks']}")
    if 'continuous_aggregates' in stats:
        print(f"  连续聚合: {stats['continuous_aggregates']}")
except Exception as e:
    print(f"  ✗ 获取统计失败: {e}")

# 清理测试数据
print("\n[清理] 删除测试数据...")
try:
    deleted = cache.clear_expired()
    print(f"  清理了 {deleted} 条过期记录")
except Exception as e:
    print(f"  清理提示: {e}")

# 关闭连接
cache.close()

print("\n" + "=" * 60)
print("TimescaleDB 测试完成!")
print("=" * 60)
