#!/bin/bash
# HER2match(LBBDM-f4) 실행에 필요한 VQGAN 사전학습 체크포인트를 받아온다.
set -e

TARGET=pretrained/vqgan/model.ckpt
URL=https://ommer-lab.com/files/latent-diffusion/vq-f4.zip

if [ -f "$TARGET" ]; then
    echo "이미 존재함: $TARGET (다시 받으려면 파일을 지우고 재실행하세요)"
    exit 0
fi

mkdir -p pretrained/vqgan
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

echo "VQGAN-4 체크포인트 다운로드 중: $URL"
curl -L "$URL" -o "$TMP_DIR/vq-f4.zip"

echo "압축 해제 중..."
unzip -q "$TMP_DIR/vq-f4.zip" -d "$TMP_DIR/extracted"

CKPT_FILE=$(find "$TMP_DIR/extracted" -name "*.ckpt" | head -n 1)
if [ -z "$CKPT_FILE" ]; then
    echo "압축 파일 안에서 .ckpt를 찾지 못했습니다. 압축 구조가 바뀐 것 같으니 $URL 을 직접 확인해 주세요." >&2
    exit 1
fi

mv "$CKPT_FILE" "$TARGET"
echo "완료: $TARGET"
