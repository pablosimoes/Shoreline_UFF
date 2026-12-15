from costa_br.catalog import InpeCatalog, MtlTimeCache

cat = InpeCatalog(time_cache=MtlTimeCache("cache_horas.json"))
cenas = cat.search(
    bbox=(-43.20, -22.95, -43.10, -22.87),   # Baía de Guanabara
    start="2020-01-01",
    end="2020-12-31",
    max_cloud=80.0,
)

print(f"{len(cenas)} cenas\n")
print(f"{'item':46s} {'instante UTC':20s} {'plat':11s} {'nuvem':>6s}  origem")
for s in cenas:
    print(f"{s.item_id:46s} {s.datetime:%Y-%m-%d %H:%M:%S}  "
          f"{s.platform:11s} {s.cloud_cover:5.0f}%  {s.time_source}")