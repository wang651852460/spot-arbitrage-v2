import psycopg2
conn = psycopg2.connect(host='8.130.120.7', port=5432, database='spot_arbitrage', user='postgres', password='123456')
cursor = conn.cursor()

# 删除旧表重新创建
cursor.execute('DROP TABLE IF EXISTS spot_prices CASCADE')
cursor.execute('DROP TABLE IF EXISTS interruption_events CASCADE')
conn.commit()

# 创建带唯一约束的表
cursor.execute('''
    CREATE TABLE spot_prices (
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
        expires_at TIMESTAMPTZ,
        CONSTRAINT spot_prices_unique UNIQUE (time, provider, region, instance_type)
    )
''')

# 转换为hypertable
cursor.execute("SELECT create_hypertable('spot_prices', 'time', chunk_time_interval => INTERVAL '1 day')")

# 创建索引
cursor.execute('CREATE INDEX idx_spot_prices_lookup ON spot_prices (provider, region, instance_type, time DESC)')
cursor.execute('CREATE INDEX idx_spot_prices_cache_key ON spot_prices (cache_key)')

conn.commit()
print('spot_prices 表重建完成')

# 创建中断事件表
cursor.execute('''
    CREATE TABLE interruption_events (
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
        expires_at TIMESTAMPTZ,
        CONSTRAINT interruption_unique UNIQUE (time, provider, region, instance_type)
    )
''')

cursor.execute("SELECT create_hypertable('interruption_events', 'time', chunk_time_interval => INTERVAL '7 days')")
cursor.execute('CREATE INDEX idx_interruption_lookup ON interruption_events (provider, region, instance_type, time DESC)')

conn.commit()
print('interruption_events 表重建完成')

# 验证约束
cursor.execute("SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'spot_prices'::regclass")
print('\nspot_prices 约束:')
for row in cursor.fetchall():
    print(f'  {row[0]}: {row[1]}')

conn.close()
print('\n完成')
