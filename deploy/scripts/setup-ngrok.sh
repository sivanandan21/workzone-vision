#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${WORKZONE_ENV_FILE:-/opt/workzone-vision/.env}"
COMPOSE_FILE="${WORKZONE_COMPOSE_FILE:-deploy/docker-compose.prod.yml}"
NGROK_CFG="${WORKZONE_NGROK_CONFIG:-/opt/workzone-vision/ngrok.yml}"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: Missing $ENV_FILE. Run deploy/scripts/ec2-bootstrap.sh first."
    exit 1
fi

read_env_var() {
    local key="$1"
    grep -E "^${key}=" "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' || true
}

upsert_env_var() {
    local key="$1"
    local val="$2"
    if grep -qE "^${key}=" "$ENV_FILE"; then
        sed -i "s|^${key}=.*|${key}=${val}|" "$ENV_FILE"
    else
        printf '%s=%s\n' "$key" "$val" >> "$ENV_FILE"
    fi
}

TOKEN="${1:-$(read_env_var NGROK_AUTHTOKEN)}"
RAW_DOMAIN="${2:-$(read_env_var NGROK_DOMAIN)}"
# Strip accidental https:// or trailing slashes if pasted as URL
DOMAIN=$(printf '%s' "$RAW_DOMAIN" | sed -E 's|^https?://||; s|/.*$||; s/[[:space:]]//g')

if [ -z "$TOKEN" ]; then
    echo "Usage: bash deploy/scripts/setup-ngrok.sh <NGROK_AUTHTOKEN> [FREE_STATIC_DOMAIN]"
    echo "Example: bash deploy/scripts/setup-ngrok.sh 2abc...xyz workzone-vision.ngrok-free.app"
    exit 1
fi

upsert_env_var "NGROK_AUTHTOKEN" "$TOKEN"
upsert_env_var "NGROK_DOMAIN" "$DOMAIN"

if [ -n "$DOMAIN" ]; then
    cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
    domain: ${DOMAIN}
EOF
    echo "Configured ngrok with free static domain: https://${DOMAIN}"
else
    cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
EOF
    echo "Configured ngrok with automatic HTTPS URL (pass a domain as 2nd arg to pin a free static domain)."
fi

chmod 640 "$NGROK_CFG" || true

echo "Starting ngrok HTTPS tunnel container..."
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --profile ngrok up -d ngrok

echo "Waiting for ngrok public HTTPS URL..."
for i in $(seq 1 15); do
    TUNNEL_JSON=$(curl -fsS http://127.0.0.1:4040/api/tunnels 2>/dev/null || true)
    PUBLIC_URL=$(printf '%s' "$TUNNEL_JSON" | grep -oE '"public_url":"https://[^"]+"' | head -n 1 | cut -d'"' -f4 || true)
    if [ -n "$PUBLIC_URL" ]; then
        echo ""
        echo "================================================================"
        echo "ngrok HTTPS Tunnel is LIVE!"
        echo "Public HTTPS URL : ${PUBLIC_URL}"
        echo "================================================================"
        exit 0
    fi
    sleep 1
done

echo "WARNING: ngrok container started, but tunnel URL not ready yet. Check logs:"
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" logs --tail=30 ngrok
