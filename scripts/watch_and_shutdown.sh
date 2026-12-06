#!/bin/bash
# 训练看护：训练进程一旦结束（正常跑完或崩溃），都关机，避免空转烧余额。
LOG=/root/train.log
FINAL_STR="[ckpt] step 99999 已保存到"

while pgrep -f "[s]lm.train" >/dev/null 2>&1; do
    sleep 120
done

sleep 60
if grep -qF "$FINAL_STR" "$LOG"; then
    REASON="正常完成（step 99999）"
else
    REASON="异常退出，见日志尾部"
fi
echo "[watch] $(date "+%F %T") 训练进程结束：$REASON，30 秒后关机" >> "$LOG"
sync
sleep 30
shutdown -h now