#!/bin/bash
# 05:00 切换：停主训练 -> 冻结主干只训 exit 头 -> 无论校准成败都关机（保护余额）
CAL_LOG=/root/calibrate.log

# 先停掉主训练看护，避免它看到训练退出后抢先关机打断校准
pkill -f "[w]atch_and_shutdown" 2>/dev/null
echo "[switch] $(date "+%F %T") 开始切换：停止主训练" >> /root/train.log

PIDS=$(pgrep -f "[s]lm.train")
if [ -n "$PIDS" ]; then
    kill $PIDS
    sleep 8
fi
if pgrep -f "[s]lm.train" >/dev/null 2>&1; then
    pkill -9 -f "[s]lm.train"
    sleep 2
fi

cd /root/autodl-tmp/slm || exit 1
nohup .venv/bin/python -m slm.calibrate_exit --config config/config.toml > "$CAL_LOG" 2>&1 &
echo "[switch] $(date "+%F %T") exit 头校准已启动 pid=$!" >> /root/train.log

while pgrep -f "[s]lm.calibrate_exit" >/dev/null 2>&1; do
    sleep 60
done
sleep 30
if grep -qF "[calibrate] 完成" "$CAL_LOG"; then
    echo "[switch] $(date "+%F %T") 校准成功，30 秒后关机" >> "$CAL_LOG"
else
    echo "[switch] $(date "+%F %T") 校准失败/异常退出，仍然关机（保护余额），日志见 /root/calibrate.log" >> "$CAL_LOG"
fi
sync
sleep 30
shutdown -h now