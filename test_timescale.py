import sys
sys.path.insert(0, 'src')
from data_collector_timescale import TimescaleDBCache, SpotPriceData, CloudProvider
from datetime import datetime, timedelta

# 测试SQLite回退模式（无需TimescaleDB服务器）
print('=== 测试TimescaleDB缓存模块 ===')
cache = TimescaleDBCache(fallback_db_path='data/test_cache.db', ttl_hours=1)
backend = 'TimescaleDB' if cache.use_timescale else 'SQLite'
print(f'使用后端: {backend}')

# 测试数据
test_data = [
    SpotPriceData(
        timestamp=datetime.now(),
        provider=CloudProvider.AWS,
        region='us-east-1',
        instance_type='m5.large',
        spot_price=0.05,
        on_demand_price=0.096
    ),
    SpotPriceData(
        timestamp=datetime.now() - timedelta(minutes=30),
        provider=CloudProvider.AWS,
        region='us-east-1',
        instance_type='m5.large',
        spot_price=0.048,
        on_demand_price=0.096
    )
]

# 写入
cache.set_spot_prices(
    'aws', 'us-east-1', 'm5.large',
    datetime.now() - timedelta(hours=1),
    datetime.now(),
    test_data
)
print(f'写入 {len(test_data)} 条记录')

# 读取
result = cache.get_spot_prices(
    'aws', 'us-east-1', 'm5.large',
    datetime.now() - timedelta(hours=1),
    datetime.now()
)
print(f'读取到 {len(result) if result else 0} 条记录')

if result:
    for r in result:
        print(f'  - {r.timestamp}: spot={r.spot_price}, savings={r.savings_percent:.1f}%')

# 统计
stats = cache.get_storage_stats()
print(f'存储统计: {stats}')

cache.close()
print('测试通过')
