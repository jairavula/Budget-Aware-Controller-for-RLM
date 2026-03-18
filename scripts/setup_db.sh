#!/bin/bash
set -e
cd "$(dirname "$0")/.."

echo "Starting pgvector container..."
docker compose up -d

echo "Waiting for postgres..."
until docker exec capstone-pgvector pg_isready -U capstone -d capstone_rag > /dev/null 2>&1; do
    sleep 1
done

echo "Ready. postgresql://capstone:capstone_dev@localhost:5433/capstone_rag"
