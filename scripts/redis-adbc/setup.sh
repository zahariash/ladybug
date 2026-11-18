#!/usr/bin/env bash
# Starts Redis 8 (Search built in) and seeds HASHes user:1..5 plus the Search index `users`.
# The adbc extension also needs libadbc_driver_manager.so.112 on the loader path, e.g.
# `apt install libadbc-driver-manager112` from Apache's Arrow apt repository.
set -euo pipefail

PORT=${PORT:-6390}
NAME=${NAME:-ladybug-redis-adbc-demo}

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    docker run -d --name "$NAME" -p "127.0.0.1:$PORT:6379" redis:8.10.1 \
        redis-server --maxmemory-policy noeviction >/dev/null
fi
timeout 30 bash -c "until redis-cli -p $PORT ping 2>/dev/null | grep -q PONG; do sleep 0.5; done"

for i in 1 2 3 4 5; do
    plan=$([ $((i % 2)) -eq 1 ] && echo pro || echo free)
    redis-cli -p "$PORT" HSET "user:$i" id "$i" plan "$plan" credits $((i * 100)) >/dev/null
done
redis-cli -p "$PORT" DEL user:6 >/dev/null
if ! redis-cli -p "$PORT" FT._LIST | grep -qx users; then
    redis-cli -p "$PORT" FT.CREATE users ON HASH PREFIX 1 user: \
        SCHEMA id NUMERIC SORTABLE plan TAG credits NUMERIC >/dev/null
fi
echo "Redis ready on 127.0.0.1:$PORT"
