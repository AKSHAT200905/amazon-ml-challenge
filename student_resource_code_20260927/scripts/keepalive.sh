#!/bin/bash
# Touch the jupyter API every 4 min, in case the platform culls "idle" servers.
while true; do curl -s -o /dev/null "${JUPYTER_SERVER_URL:-http://localhost:8888/}api" ; sleep 240; done
