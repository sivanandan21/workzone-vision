#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${WORKZONE_ENV_FILE:-/opt/workzone-vision/.env}"
COMPOSE_FILE="${WORKZONE_COMPOSE_FILE:-deploy/docker-compose.prod.yml}"
NGROK_CFG="${WORKZONE_NGROK_CONFIG:-/opt/workzone-vision/ngrok.yml}"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: Missing $ENV_FILE. Run deploy/scripts/ec2-bootstrap.sh first."
    exit 1
fi

NGROK_TOKEN=$(grep -E '^NGROK_AUTHTOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' || true)
NGROK_DOMAIN_VAL=$(grep -E '^NGROK_DOMAIN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' | sed -E 's|^https?://||; s|/.*$||; s/[[:space:]]//g' || true)

COMPOSE_PROFILES=()
if [ -n "$NGROK_TOKEN" ]; then
    if [ -n "$NGROK_DOMAIN_VAL" ]; then
        cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
    domain: ${NGROK_DOMAIN_VAL}
EOF
    else
        cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
EOF
    fi
    COMPOSE_PROFILES+=(--profile ngrok)
    echo "ngrok HTTPS tunnel enabled in deploy."
fi

echo "=== Deploying WorkZone Vision (PostgreSQL + Backend + Dashboard) ==="
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "${COMPOSE_PROFILES[@]}" up -d --build --remove-orphans

echo "Waiting for health check at http://127.0.0.1/api/health ..."
for i in $(seq 1 30); do
    if curl -fsS http://127.0.0.1/api/health >/dev/null 2>&1; then
        echo "Health check PASSED:"
        curl -fsS http://127.0.0.1/api/health
        echo ""
        if [ -n "$NGROK_TOKEN" ]; then
            NGROK_URL=$(curl -fsS http://127.0.0.1:4040/api/tunnels 2>/dev/null | grep -oE '"public_url":"https://[^"]+"' | head -n 1 | cut -d'"' -f4 || true)
            if [ -n "$NGROK_URL" ]; then
                echo "ngrok Public HTTPS URL: ${NGROK_URL}"
            fi
        fi
        docker image prune -f >/dev/null 2>&1 || true
        exit 0
    fi
    sleep 2
done

echo "ERROR: Backend health check failed after 60s."
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" logs --tail=80 backend frontend postgres
exit 1
