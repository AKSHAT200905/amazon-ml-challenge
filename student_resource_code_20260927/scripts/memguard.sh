#!/bin/bash
# Container memory watchdog. memory.oom.group=1 means a cgroup OOM kills the
# WHOLE container (jupyter + every job). Instead, above LIMIT_GB we SIGKILL the
# largest python pipeline process (never jupyter) and log it.
LIMIT_GB=${LIMIT_GB:-48}
LOG=/home/jovyan/shared/aryan_amazon_ml/project/student_resource/logs/memguard.log
limit=$((LIMIT_GB*1024*1024*1024))
while true; do
  cur=$(cat /sys/fs/cgroup/memory.current)
  anon=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
  if [ "$anon" -gt "$limit" ]; then
    victim=$(ps -eo pid,rss,cmd --sort=-rss | awk '/python/ && /-m src\.|src\// && !/jupyter/ {print $1; exit}')
    echo "$(date -u +%FT%TZ) anon=$((anon>>30))G cur=$((cur>>30))G > ${LIMIT_GB}G; killing $victim: $(ps -o cmd= -p $victim)" >> $LOG
    [ -n "$victim" ] && kill -9 $victim
    sleep 5
  fi
  sleep 1
done
