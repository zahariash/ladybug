# Joins live Redis HASH data with graph data through the adbc extension. Run setup.sh first, then:
#   uv run --no-project --python 3.14 --with ladybug==0.22.3 --with adbc-driver-redis==0.0.18 python -I demo.py
import importlib.util
import pathlib
import subprocess
import sys

import ladybug

DEFAULT_DRIVER = pathlib.Path(
    importlib.util.find_spec("adbc_driver_redis").submodule_search_locations[0],
    "libadbc_driver_redis.so",
)
driver = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_DRIVER)
port = sys.argv[2] if len(sys.argv) > 2 else "6390"

db = ladybug.Database(":memory:")
c = ladybug.Connection(db)


def q(s):
    print(">>", " ".join(s.split()))
    r = c.execute(s)
    rows = []
    while r.has_next():
        rows.append(r.get_next())
    for row in rows:
        print("  ", row)
    return rows


def redis(*args):
    subprocess.run(["redis-cli", "-p", port, *args], check=True, stdout=subprocess.DEVNULL)


JOIN = """LOAD FROM r.users WHERE plan = 'pro'
MATCH (p:Person)-[:KNOWS]->(f:Person) WHERE p.id = id
RETURN p.name, plan, credits, collect(f.name) ORDER BY p.name"""
PRO = "MATCH (u:r.users) WHERE u.plan = 'pro' RETURN u.id, u.credits ORDER BY u.id"

q("CREATE NODE TABLE Person(id INT64, name STRING, PRIMARY KEY(id))")
q("CREATE REL TABLE KNOWS(FROM Person TO Person)")
q("UNWIND [{i:1,n:'Ada'},{i:2,n:'Bo'},{i:3,n:'Cy'},{i:4,n:'Di'},{i:5,n:'Ed'}] AS r CREATE (:Person {id: r.i, name: r.n})")
q("UNWIND [[1,2],[1,3],[3,4],[3,5],[5,1]] AS e MATCH (a:Person {id: e[1]}), (b:Person {id: e[2]}) CREATE (a)-[:KNOWS]->(b)")
q("LOAD adbc")
q(f"""ATTACH 'redis://127.0.0.1:{port}/0' AS r (dbtype adbc, driver='{driver}', tables='users',
  schema='redis_foreign', `adbc.redis.foreign_indexes`='true', `adbc.redis.default_schema`='redis_foreign')""")

try:
    assert q("LOAD FROM r.users RETURN count(*)") == [[5]]
    assert q(JOIN) == [
        ["Ada", "pro", 100, ["Bo", "Cy"]],
        ["Cy", "pro", 300, ["Di", "Ed"]],
        ["Ed", "pro", 500, ["Ada"]],
    ]
    assert q(PRO) == [[1, 100], [3, 300], [5, 500]]

    print("-- Redis: user:1 credits=777, user:5 plan=free, new user:6 (pro)")
    redis("HSET", "user:1", "credits", "777")
    redis("HSET", "user:5", "plan", "free")
    redis("HSET", "user:6", "id", "6", "plan", "pro", "credits", "600")

    assert q("LOAD FROM r.users RETURN count(*)") == [[6]]
    assert q(JOIN) == [
        ["Ada", "pro", 777, ["Bo", "Cy"]],
        ["Cy", "pro", 300, ["Di", "Ed"]],
    ]
    assert q(PRO) == [[1, 777], [3, 300], [6, 600]]
    print("PASS: live Redis changes visible in the same session")
finally:
    redis("HSET", "user:1", "credits", "100")
    redis("HSET", "user:5", "plan", "pro")
    redis("DEL", "user:6")
