#!/bin/bash

echo "========================================"
echo "FunASR 热词功能对比测试脚本"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ASR_MODEL="iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
VAD_MODEL="fsmn-vad"
PUNC_MODEL="ct-punc-c"

DEVICE="cuda"
NGPU=1
NCPU=4
CLAS_SCALE=1.0

TEST_CONFIG=""
AUDIO_DIR=""
HOTWORDS_FILE="test_hotwords.txt"
OUTPUT_REPORT="hotword_test_report.md"
DEMO_MODE=false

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
        --test_config=*)
            TEST_CONFIG="${1#*=}"
            shift
            ;;
        --audio_dir=*)
            AUDIO_DIR="${1#*=}"
            shift
            ;;
        --hotwords_file=*)
            HOTWORDS_FILE="${1#*=}"
            shift
            ;;
        --clas_scale=*)
            CLAS_SCALE="${1#*=}"
            shift
            ;;
        --output_report=*)
            OUTPUT_REPORT="${1#*=}"
            shift
            ;;
        --demo)
            DEMO_MODE=true
            shift
            ;;
        --help|-h)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --asr_model=MODEL      ASR 模型 (默认: $ASR_MODEL)"
            echo "  --vad_model=MODEL      VAD 模型 (默认: $VAD_MODEL)"
            echo "  --punc_model=MODEL     标点模型 (默认: $PUNC_MODEL)"
            echo "  --device=DEVICE        设备: cuda 或 cpu (默认: $DEVICE)"
            echo "  --ngpu=N               GPU 数量 (默认: $NGPU, 0 表示使用 CPU)"
            echo "  --ncpu=N               CPU 线程数 (默认: $NCPU)"
            echo "  --test_config=PATH     测试配置 JSON 文件路径"
            echo "  --audio_dir=PATH       音频文件目录"
            echo "  --hotwords_file=PATH   热词文件路径 (默认: $HOTWORDS_FILE)"
            echo "  --clas_scale=FLOAT     热词权重系数 (默认: $CLAS_SCALE, 建议 1.0-3.0)"
            echo "  --output_report=PATH   输出报告路径 (默认: $OUTPUT_REPORT)"
            echo "  --demo                 使用演示模式（无需实际音频）"
            echo "  --help, -h             显示帮助信息"
            echo ""
            echo "示例:"
            echo "  # 演示模式（无需音频）"
            echo "  $0 --demo"
            echo ""
            echo "  # 使用配置文件进行真实测试"
            echo "  $0 --test_config=test_config_example.json --audio_dir=./audio"
            echo ""
            echo "  # 使用热词文件和自定义权重"
            echo "  $0 --hotwords_file=test_hotwords.txt --clas_scale=2.0 --audio_dir=./audio"
            echo ""
            echo "  # 使用 CPU 模式"
            echo "  $0 --device=cpu --ngpu=0 --demo"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "========================================"
echo "测试配置:"
echo "  ASR 模型: $ASR_MODEL"
echo "  VAD 模型: $VAD_MODEL"
echo "  标点模型: $PUNC_MODEL"
echo "  设备: $DEVICE"
echo "  GPU 数量: $NGPU"
echo "  CPU 线程: $NCPU"
echo "  热词权重 (clas_scale): $CLAS_SCALE"
echo "  测试配置: ${TEST_CONFIG:-未指定}"
echo "  音频目录: ${AUDIO_DIR:-未指定}"
echo "  热词文件: ${HOTWORDS_FILE:-未指定}"
echo "  输出报告: $OUTPUT_REPORT"
echo "  演示模式: $DEMO_MODE"
echo "========================================"

CMD_ARGS="--asr_model=$ASR_MODEL --vad_model=$VAD_MODEL --punc_model=$PUNC_MODEL"
CMD_ARGS="$CMD_ARGS --device=$DEVICE --ngpu=$NGPU --ncpu=$NCPU"
CMD_ARGS="$CMD_ARGS --clas_scale=$CLAS_SCALE --output_report=$OUTPUT_REPORT"

if [ -n "$TEST_CONFIG" ]; then
    CMD_ARGS="$CMD_ARGS --test_config=$TEST_CONFIG"
fi

if [ -n "$AUDIO_DIR" ]; then
    CMD_ARGS="$CMD_ARGS --audio_dir=$AUDIO_DIR"
fi

if [ -n "$HOTWORDS_FILE" ] && [ -f "$HOTWORDS_FILE" ]; then
    CMD_ARGS="$CMD_ARGS --hotwords_file=$HOTWORDS_FILE"
fi

if [ "$DEMO_MODE" = true ]; then
    CMD_ARGS="$CMD_ARGS --demo"
fi

echo "执行命令: python3 test_hotword_comparison.py $CMD_ARGS"
echo "========================================"

python3 test_hotword_comparison.py $CMD_ARGS

echo ""
echo "========================================"
echo "测试完成!"
echo "报告文件: $OUTPUT_REPORT"
echo "========================================"
