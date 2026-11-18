# Redis HASHes through the adbc extension

Attaches a Redis Search index as a table and joins it with graph data in one Cypher query. Redis changes are visible to the next query in the same session.

## Install

Prerequisites: `docker`, `redis-cli` and [`uv`](https://docs.astral.sh/uv/).

The released `adbc` extension links against `libadbc_driver_manager.so.112` (ADBC 1.12), which must be on the loader path.

Ubuntu 22.04/24.04 and Debian 13 (trixie), from Apache's Arrow apt repository:

```bash
wget https://packages.apache.org/artifactory/arrow/$(lsb_release --id --short | tr 'A-Z' 'a-z')/apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb
sudo apt install -y ./apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb
sudo apt update && sudo apt install -y libadbc-driver-manager112
```

Debian 12 (bookworm) only has `libadbc-driver-manager111` there. Use conda-forge instead and put its `lib` directory on `LD_LIBRARY_PATH`:

```bash
micromamba create -p ./adbc-env -c conda-forge 'libadbc-driver-manager=1.12'
export LD_LIBRARY_PATH=$PWD/adbc-env/lib
```

AlmaLinux 9: `adbc-driver-manager1-libs-24-1` from the same Apache repository.

Check that it resolves:

```bash
ldconfig -p | grep libadbc_driver_manager.so.112
```

The Redis ADBC driver (`adbc-driver-redis`) and `ladybug` come from PyPI; `uv run` below fetches them. `INSTALL adbc` downloads the extension on first use.

## Run

```bash
./setup.sh
uv run --no-project --python 3.14 --with ladybug==0.22.3 --with adbc-driver-redis==0.0.18 python -I demo.py
```

`setup.sh` starts `redis:8.10.1` as container `ladybug-redis-adbc-demo` on `127.0.0.1:6390` (override with `PORT` / `NAME`), seeds HASHes `user:1..5` and creates the Search index `users`. `demo.py` takes an optional driver path and port: `demo.py <libadbc_driver_redis.so> <port>`. It restores the Redis data when it finishes.

Remove the container with `docker rm -f ladybug-redis-adbc-demo`.

## Attach options

```cypher
LOAD adbc;
ATTACH 'redis://127.0.0.1:6390/0' AS r (dbtype adbc,
  driver='/path/to/libadbc_driver_redis.so', tables='users', schema='redis_foreign',
  `adbc.redis.foreign_indexes`='true', `adbc.redis.default_schema`='redis_foreign');
```

`foreign_indexes` exposes application HASH Search indexes as read-only tables in schema `redis_foreign`. `default_schema` is needed because the extension queries `SELECT ... FROM "users"` without a schema. These are driver 0.0.18 options; newer drivers need `adbc.redis.foreign_indexes_mode=unmanaged` for live reads.
