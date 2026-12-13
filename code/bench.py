# Domain registry: loads the retail, flights and weather benchmark modules.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""三个领域的模板合在一起（题号 R / F / W 开头，不重复），给评测、代理、E2 检测脚本用。本文件不单独跑。
出题（造数据、注入、抽样本）仍按领域各用各的模块：bench_retail / bench_flights / bench_weather。"""
import bench_flights
import bench_retail
import bench_weather

DOMAINS = {"retail": bench_retail, "flights": bench_flights, "weather": bench_weather}
TEMPLATES = {**bench_retail.TEMPLATES, **bench_flights.TEMPLATES, **bench_weather.TEMPLATES}
assert len(TEMPLATES) == sum(len(m.TEMPLATES) for m in DOMAINS.values())
compare = bench_retail.compare
Template = bench_retail.Template
