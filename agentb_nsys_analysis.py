# Agent B2 — nsys sqlite analysis: top kernels, NVTX stages, launch overhead
import sqlite3, sys

DB = sys.argv[1] if len(sys.argv) > 1 else 'agentb_prof_full.sqlite'
db = sqlite3.connect(DB)
cur = db.cursor()

def q(sql):
    return cur.execute(sql).fetchall()

# --- NVTX ranges (stage markers) ---
print("=== NVTX top ranges by duration ===")
try:
    rows = q("""
      SELECT s.value AS name, COUNT(*) AS n, SUM(e.end - e.start)/1e6 AS total_ms,
             AVG(e.end - e.start)/1e6 AS avg_ms, MAX(e.end - e.start)/1e6 AS max_ms
      FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
      WHERE e.end IS NOT NULL
      GROUP BY e.textId ORDER BY total_ms DESC LIMIT 25
    """)
    for r in rows:
        print(f"  {r[0]!s:40s} n={r[1]:6d} total={r[2]:10.1f}ms avg={r[3]:9.2f}ms max={r[4]:9.1f}ms")
except Exception as ex:
    print("  NVTX err:", ex)

# --- Kernel totals ---
print("\n=== Top 25 kernels by total GPU time ===")
rows = q("""
  SELECT s.value AS name, COUNT(*) AS n, SUM(k.end-k.start)/1e6 AS total_ms,
         AVG(k.end-k.start)/1e3 AS avg_us, MAX(k.end-k.start)/1e3 AS max_us
  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id
  GROUP BY k.demangledName ORDER BY total_ms DESC LIMIT 25
""")
tot_all = q("SELECT SUM(end-start)/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL")[0][0]
n_all = q("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL")[0][0]
print(f"  (all kernels: n={n_all}, total={tot_all:.1f}ms)")
for r in rows:
    print(f"  {r[0][:90]:90s} n={r[1]:7d} tot={r[2]:9.1f}ms avg={r[3]:8.1f}us max={r[4]:9.1f}us")

# --- Memcpy / Memset ---
print("\n=== Memcpy/Memset ===")
for r in q("""SELECT s.value, COUNT(*), SUM(end-start)/1e6 FROM CUPTI_ACTIVITY_KIND_MEMCPY m
  LEFT JOIN StringIds s ON m.demangledName=s.id GROUP BY m.demangledName ORDER BY 3 DESC LIMIT 8"""):
    print(f"  memcpy {r[0]!s:30s} n={r[1]} tot={r[2]:.1f}ms")
for r in q("SELECT COUNT(*), SUM(end-start)/1e6 FROM CUPTI_ACTIVITY_KIND_MEMSET"):
    print(f"  memset n={r[0]} tot={(r[1] or 0):.1f}ms")

# --- Kernel duration distribution (launch overhead signal) ---
print("\n=== Kernel duration histogram ===")
rows = q("""SELECT CASE WHEN end-start<10000 THEN '<10us' WHEN end-start<50000 THEN '10-50us'
  WHEN end-start<200000 THEN '50-200us' WHEN end-start<1000000 THEN '0.2-1ms' ELSE '>1ms' END b,
  COUNT(*), SUM(end-start)/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY b ORDER BY 2 DESC""")
for r in rows:
    print(f"  {r[0]:10s} n={r[1]:7d} tot={r[2]:9.1f}ms")

# --- Gaps between kernels on GPU (idle/launch overhead estimate) ---
print("\n=== GPU busy vs span ===")
r = q("""SELECT MIN(start), MAX(end), SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL""")[0]
span = (r[1]-r[0])/1e6; busy = r[2]/1e6
print(f"  span={span:.1f}ms busy={busy:.1f}ms idle={span-busy:.1f}ms ({100*(span-busy)/span:.1f}%)")

# --- Runtime API launch costs ---
print("\n=== Top CUDA runtime APIs by total time ===")
try:
    for r in q("""SELECT s.value, COUNT(*), SUM(x.end-x.start)/1e6, AVG(x.end-x.start)/1e3
      FROM CUPTI_ACTIVITY_KIND_RUNTIME x JOIN StringIds s ON x.nameId = s.id
      GROUP BY x.nameId ORDER BY 3 DESC LIMIT 10"""):
        print(f"  {r[0]!s:45s} n={r[1]:8d} tot={r[2]:9.1f}ms avg={r[3]:8.1f}us")
except Exception as ex:
    print("  runtime err:", ex)
    # fallback: list columns
    cols = [c[1] for c in q("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")]
    print("  runtime cols:", cols)
