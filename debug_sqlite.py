import sqlite3
from datetime import datetime

# 检查数据库内容
conn = sqlite3.connect('data/test_cache2.db')
cursor = conn.cursor()

# 查看表结构
cursor.execute("PRAGMA table_info(spot_price_cache)")
print('表结构:')
for col in cursor.fetchall():
    print(f'  {col}')

# 查看数据
cursor.execute('SELECT * FROM spot_price_cache')
rows = cursor.fetchall()
print(f'\n记录数: {len(rows)}')
for row in rows:
    print(f'  id={row[0]}, key={row[1]}, expires={row[6]}')

# 检查时间比较
now_str = datetime.now().isoformat()
cursor.execute('SELECT expires_at FROM spot_price_cache WHERE expires_at > ?', (now_str,))
result = cursor.fetchall()
print(f'\n当前时间: {now_str}')
print(f'未过期记录: {len(result)}')

# 直接比较
for row in rows:
    expires = row[6]
    print(f'  expires={expires}, now={now_str}, expired={expires < now_str}')

conn.close()
