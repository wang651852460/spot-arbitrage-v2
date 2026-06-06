import psycopg2
conn = psycopg2.connect(host='8.130.120.7', port=5432, database='spot_arbitrage', user='postgres', password='123456')
cursor = conn.cursor()

print("=== 索引 ===")
cursor.execute("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'spot_prices'")
for row in cursor.fetchall():
    print(row)

print("\n=== 约束 ===")
cursor.execute("SELECT conname, contype, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'spot_prices'::regclass")
for row in cursor.fetchall():
    print(row)

print("\n=== 表结构 ===")
cursor.execute("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'spot_prices'")
for row in cursor.fetchall():
    print(row)

conn.close()
