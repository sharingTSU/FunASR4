#!/bin/bash

echo "========================================"
echo "FunASR Gradio Demo 热词增强版 - 启动脚本"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "当前目录: $(pwd)"

ASR_MODEL="iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
VAD_MODEL="fsmn-vad"
PUNC_MODEL="ct-punc-c"

DEVICE="cuda"
NGPU=1
NCPU=4
PORT=7860
HOST="0.0.0.0"

while [[ $# -gt 0 ]]; do
    case $1 in
        --asr_model=*)
            ASR_MODEL="${1#*=}"
            shift
            ;;
        --vad_model=*)
            VAD_MODEL="${1#*=}"
            shift
            ;;
        --punc_model=*)
            PUNC_MODEL="${1#*=}"
            shift
            ;;
        --device=*)
            DEVICE="${1#*=}"
            shift
            ;;
        --ngpu=*)
            NGPU="${1#*=}"
            shift
            ;;
        --ncpu=*)
            NCPU="${1#*=}"
            shift
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --help|-h)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --asr_model=MODEL    ASR 模型 (默认: $ASR_MODEL)"
            echo "  --vad_model=MODEL    VAD 模型 (默认: $VAD_MODEL)"
            echo "  --punc_model=MODEL   标点模型 (默认: $PUNC_MODEL)"
            echo "  --device=DEVICE      设备: cuda 或 cpu (默认: $DEVICE)"
            echo "  --ngpu=N             GPU 数量 (默认: $NGPU, 0 表示使用 CPU)"
            echo "  --ncpu=N             CPU 线程数 (默认: $NCPU)"
            echo "  --port=PORT          Gradio 端口 (默认: $PORT)"
            echo "  --host=HOST          Gradio 主机 (默认: $HOST)"
            echo "  --help, -h           显示帮助信息"
            echo ""
            echo "热词支持的模型:"
            echo "  - iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
            echo "  - iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "========================================"
echo "配置参数:"
echo "  ASR 模型: $ASR_MODEL"
echo "  VAD 模型: $VAD_MODEL"
echo "  标点模型: $PUNC_MODEL"
echo "  设备: $DEVICE"
echo "  GPU 数量: $NGPU"
echo "  CPU 线程: $NCPU"
echo "  端口: $PORT"
echo "  主机: $HOST"
echo "========================================"

check_dependency() {
    python3 -c "import $1" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "警告: 依赖包 $1 未安装，正在尝试安装..."
        pip3 install $1
    fi
}

echo "检查依赖包..."
check_dependency gradio
check_dependency numpy
check_dependency soundfile

echo "========================================"
echo "启动 FunASR Gradio Demo..."
echo "访问地址: http://$HOST:$PORT"
echo "========================================"

python3 gradio_demo_with_hotwords.py \
    --asr_model "$ASR_MODEL" \
    --vad_model "$VAD_MODEL" \
    --punc_model "$PUNC_MODEL" \
    --device "$DEVICE" \
    --ngpu "$NGPU" \
    --ncpu "$NCPU" \
    --port "$PORT" \
    --host "$HOST"
