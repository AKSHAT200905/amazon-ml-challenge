#!/bin/bash
# Keep-alive v2: local jupyter API + the platform web service (goes through the platform proxy), every 4 min.
while true; do
  curl -s -m 10 -o /dev/null "http://localhost:8888/api"
  curl -s -m 10 -o /dev/null "http://${ITSEPT2026_3401S_WEB_SERVICE_SERVICE_HOST}/"
  sleep 240
done
