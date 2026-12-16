#!/bin/bash
# Heartbeat: every 2 min, AUTHENTICATED jupyter API reads (update the server's last_activity), the platform web
# service (through the platform proxy), and a timestamp file. Token is read from jupyter's runtime file, never printed.
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
RT=$(ls /home/jovyan/.local/share/jupyter/runtime/jpserver-*.json 2>/dev/null | head -1)
while true; do
  TOK=$(python3 -c "import json,sys;print(json.load(open('$RT')).get('token',''))" 2>/dev/null)
  a=$(curl -s -m 10 -o /dev/null -w "%{http_code}" -H "Authorization: token $TOK" "http://localhost:8888/api/status")
  b=$(curl -s -m 10 -o /dev/null -w "%{http_code}" -H "Authorization: token $TOK" "http://localhost:8888/api/contents/shared?content=0")
  c=$(curl -s -m 10 -o /dev/null -w "%{http_code}" "http://${ITSEPT2026_3401S_WEB_SERVICE_SERVICE_HOST}/")
  echo "$(date -u +%FT%TZ) status=$a contents=$b platform=$c" > logs/heartbeat.txt
  sleep 120
done
