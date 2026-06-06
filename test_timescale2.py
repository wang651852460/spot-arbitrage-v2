import sys
sys.path.insert(0, 'src')
from data_collector_timescale import TimescaleDBCache, SpotPriceData, CloudProvider, InterruptionEvent
from datetime import datetime, timedelta

# 使用新的数据库文件测试
cache = TimescaleDBCache(fallback_db_path='data/test_cache3.db', ttl_hours=1)
print(f'使用后端: {"TimescaleDB" if cache.use_timescale else "SQLite"}')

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

start = datetime.now() - timedelta(hours=1)
end = datetime.now()

# 写入
cache.set_spot_prices('aws', 'us-east-1', 'm5.large', start, end, test_data)
print(f'写入 {len(test_data)} 条记录')

# 立即读取（使用相同的start/end）
result = cache.get_spot_prices('aws', 'us-east-1', 'm5.large', start, end)
print(f'读取结果数量: {len(result) if result else 0}')

if result:
    for r in result:
        print(f'  - {r.timestamp}: spot={r.spot_price}, savings={r.savings_percent:.1f}%')
else:
    # 调试：检查数据库
    import sqlite3
    conn = sqlite3.connect('data/test_cache3.db')
    cursor = conn.cursor()
    cursor.execute("SELECT cache_key, datetime(expires_at), datetime('now') FROM spot_price_cache")
    for row in cursor.fetchall():
        print(f'  DB: key={row[0]}, expires={row[1]}, now={row[2]}')
    conn.close()

# 测试中断事件
interruption = InterruptionEvent(
    timestamp=datetime.now(),
    provider=CloudProvider.AWS,
    region='us-east-1',
    instance_type='m5.large',
    interruption_type='capacity'
)
cache.set_interruptions('aws', 'us-east-1', 'm5.large', start, end, [interruption])
int_result = cache.get_interruptions('aws', 'us-east-1', 'm5.large', start, end)
print(f'中断事件读取: {len(int_result) if int_result else 0} 条')

# 统计
stats = cache.get_storage_stats()
print(f'存储统计: {stats}')

cache.close()
print('测试完成')
