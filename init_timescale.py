"""
初始化TimescaleDB数据库
自动创建数据库、扩展和表结构
"""
import sys
sys.path.insert(0, 'src')

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from config import ConfigManager

print("=" * 60)
print("TimescaleDB 数据库初始化")
print("=" * 60)

# 加载配置
config = ConfigManager('config/default_config.yaml').get_config()
ts_config = config.database.timescale

print(f"\n连接信息:")
print(f"  Host: {ts_config.host}")
print(f"  Port: {ts_config.port}")
print(f"  User: {ts_config.user}")
print(f"  Target DB: {ts_config.database}")

# 1. 连接到postgres默认数据库创建目标数据库
print("\n[1/4] 检查并创建数据库...")
try:
    conn = psycopg2.connect(
        host=ts_config.host,
        port=ts_config.port,
        database='postgres',
        user=ts_config.user,
        password=ts_config.password
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cursor = conn.cursor()

    # 检查数据库是否存在
    cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (ts_config.database,))
    exists = cursor.fetchone()

    if not exists:
        cursor.execute(f"CREATE DATABASE {ts_config.database}")
        print(f"  ✓ 数据库 '{ts_config.database}' 创建成功")
    else:
        print(f"  ! 数据库 '{ts_config.database}' 已存在")

    cursor.close()
    conn.close()
except Exception as e:
    print(f"  ✗ 创建数据库失败: {e}")
    sys.exit(1)

# 2. 连接到目标数据库创建扩展和表
print("\n[2/4] 创建TimescaleDB扩展...")
try:
    conn = psycopg2.connect(
        host=ts_config.host,
        port=ts_config.port,
        database=ts_config.database,
        user=ts_config.user,
        password=ts_config.password
    )
    conn.autocommit = True
    cursor = conn.cursor()

    # 创建TimescaleDB扩展
    cursor.execute("CREATE EXTENSION IF NOT EXISTS timescaledb;")
    print("  ✓ TimescaleDB扩展已创建")

    # 验证扩展
    cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
    version = cursor.fetchone()
    if version:
        print(f"  TimescaleDB版本: {version[0]}")

except Exception as e:
    print(f"  ✗ 创建扩展失败: {e}")
    sys.exit(1)

# 3. 创建表结构
print("\n[3/4] 创建数据表...")
try:
    # Spot价格表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS spot_prices (
            time TIMESTAMPTZ NOT NULL,
            provider TEXT NOT NULL,
            region TEXT NOT NULL,
            instance_type TEXT NOT NULL,
            spot_price DOUBLE PRECISION NOT NULL,
            on_demand_price DOUBLE PRECISION NOT NULL,
            availability_zone TEXT,
            savings_percent DOUBLE PRECISION,
            cache_key TEXT,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            expires_at TIMESTAMPTZ
        )
    ''')
    print("  ✓ spot_prices 表已创建")

    # 转换为hypertable
    cursor.execute('''
        SELECT create_hypertable('spot_prices', 'time',
            if_not_exists => TRUE,
            chunk_time_interval => INTERVAL '1 day'
        )
    ''')
    print("  ✓ spot_prices 已转换为 hypertable")

    # 中断事件表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interruption_events (
            time TIMESTAMPTZ NOT NULL,
            provider TEXT NOT NULL,
            region TEXT NOT NULL,
            instance_type TEXT NOT NULL,
            instance_id TEXT,
            interruption_type TEXT DEFAULT 'capacity',
            duration_minutes DOUBLE PRECISION,
            recovery_time TIMESTAMPTZ,
            cache_key TEXT,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            expires_at TIMESTAMPTZ
        )
    ''')
    print("  ✓ interruption_events 表已创建")

    cursor.execute('''
        SELECT create_hypertable('interruption_events', 'time',
            if_not_exists => TRUE,
            chunk_time_interval => INTERVAL '7 days'
        )
    ''')
    print("  ✓ interruption_events 已转换为 hypertable")

except Exception as e:
    print(f"  ✗ 创建表失败: {e}")
    sys.exit(1)

# 4. 创建索引
print("\n[4/4] 创建索引...")
try:
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_spot_prices_lookup
        ON spot_prices (provider, region, instance_type, time DESC)
    ''')
    print("  ✓ spot_prices 查询索引已创建")

    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_spot_prices_cache_key
        ON spot_prices (cache_key)
    ''')
    print("  ✓ spot_prices 缓存键索引已创建")

    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_interruption_lookup
        ON interruption_events (provider, region, instance_type, time DESC)
    ''')
    print("  ✓ interruption_events 索引已创建")

except Exception as e:
    print(f"  ✗ 创建索引失败: {e}")

# 5. 创建连续聚合视图
print("\n[5/5] 创建连续聚合视图...")
try:
    cursor.execute('''
        CREATE MATERIALIZED VIEW IF NOT EXISTS spot_prices_hourly
        WITH (timescaledb.continuous) AS
        SELECT
            time_bucket('1 hour', time) AS bucket,
            provider,
            region,
            instance_type,
            AVG(spot_price) AS avg_price,
            MIN(spot_price) AS min_price,
            MAX(spot_price) AS max_price,
            AVG(savings_percent) AS avg_savings
        FROM spot_prices
        GROUP BY bucket, provider, region, instance_type
    ''')
    print("  ✓ spot_prices_hourly 连续聚合视图已创建")

except Exception as e:
    print(f"  ! 连续聚合视图创建提示: {e}")
    print("  (可能需要手动在psql中执行: CREATE EXTENSION timescaledb;)")

# 清理
cursor.close()
conn.close()

print("\n" + "=" * 60)
print("TimescaleDB 初始化完成!")
print("=" * 60)
print("\n现在可以运行: python test_timescale_live.py")
