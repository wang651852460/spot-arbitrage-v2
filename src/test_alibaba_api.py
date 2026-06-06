"""测试阿里云API连接"""
import os
from alibabacloud_ecs20140526.client import Client
from alibabacloud_ecs20140526.models import DescribeSpotPriceHistoryRequest
from alibabacloud_tea_openapi import models as open_api_models

# 从环境变量读取密钥
access_key_id = os.environ.get("ALIBABA_ACCESS_KEY_ID")
access_key_secret = os.environ.get("ALIBABA_ACCESS_KEY_SECRET")

if not access_key_id or not access_key_secret:
    print("❌ 请先设置环境变量:")
    print('   $env:ALIBABA_ACCESS_KEY_ID = "你的Key"')
    print('   $env:ALIBABA_ACCESS_KEY_SECRET = "你的Secret"')
    exit(1)

# 创建客户端
config = open_api_models.Config(
    access_key_id=access_key_id,
    access_key_secret=access_key_secret,
    region_id='cn-hangzhou',
    endpoint='ecs.cn-hangzhou.aliyuncs.com'
)
client = Client(config)

# 查询抢占式实例价格
request = DescribeSpotPriceHistoryRequest(
    region_id='cn-hangzhou',
    network_type='vpc',
    instance_type='ecs.g7.large',
    spot_duration=1,
    start_time='2026-06-01T00:00:00Z',
    end_time='2026-06-04T00:00:00Z'
)

print("🔍 正在查询阿里云抢占式实例价格...")
print(f"   地域: cn-hangzhou")
print(f"   实例: ecs.g7.large")
print()

try:
    response = client.describe_spot_price_history(request)
    prices = response.body.spot_prices.spot_price_type

    if prices:
        print(f"✅ 查询成功! 共获取 {len(prices)} 条价格记录")
        print()
        print(f"{'时间':<25} {'可用区':<18} {'抢占式价格':<12} {'按需价格':<12} {'折扣':<8}")
        print("-" * 75)

        for p in prices[-10:]:  # 显示最近10条
            discount = (1 - float(p.spot_price) / float(p.origin_price)) * 100
            print(f"{p.timestamp:<25} {p.zone_id:<18} "
                  f"¥{float(p.spot_price):<11.4f} ¥{float(p.origin_price):<11.4f} "
                  f"{discount:.1f}%")
    else:
        print("⚠️ 未获取到价格数据，可能该区域暂无抢占式实例供应")

except Exception as e:
    print(f"❌ 查询失败: {e}")
    print()
    print("可能原因:")
    print("1. AccessKey无效或过期")
    print("2. 未开通ECS服务")
    print("3. 账户余额不足")
    print("4. RAM用户缺少AliyunECSReadOnlyAccess权限")