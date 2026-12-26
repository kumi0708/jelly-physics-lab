#!/bin/bash
# 全モードを 4 並列・各 40 秒の上限付きで試運転する
q=${1:-medium}; modes=${2:-floor,cloth,drop,collide,compress,net,vibrate,pull,hang,slope,rotate}
d=$(mktemp -d)
echo "$modes" | tr ',' '\n' | xargs -P 4 -I{} perl -e 'alarm 40; exec @ARGV' bash -c "npx tsx scripts/probe.ts $q {} $3 > $d/{}.txt 2>&1 || echo 'FAILED {}' >> $d/{}.txt"
cat $d/*.txt
