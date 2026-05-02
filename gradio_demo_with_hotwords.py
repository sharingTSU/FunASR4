#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np

from funasr import AutoModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DEFAULT_ASR_MODEL = "paraformer-zh"
DEFAULT_CONTEXTUAL_MODEL = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
DEFAULT_VAD_MODEL = "fsmn-vad"
DEFAULT_PUNC_MODEL = "ct-punc-c"

asr_model = None
vad_model = None
punc_model = None
model_kwargs = {}


def parse_args():
    parser = argparse.ArgumentParser(description="FunASR Gradio Demo with Hotword Support")
    parser.add_argument(
        "--asr_model",
        type=str,
        default=DEFAULT_CONTEXTUAL_MODEL,
        help=f"ASR model (default: {DEFAULT_CONTEXTUAL_MODEL}, use contextual model for hotword support)"
    )
    parser.add_argument(
        "--vad_model",
        type=str,
        default=DEFAULT_VAD_MODEL,
        help=f"VAD model (default: {DEFAULT_VAD_MODEL})"
    )
    parser.add_argument(
        "--punc_model",
        type=str,
        default=DEFAULT_PUNC_MODEL,
        help=f"Punctuation model (default: {DEFAULT_PUNC_MODEL})"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: cuda or cpu (default: cuda)"
    )
    parser.add_argument(
        "--ngpu",
        type=int,
        default=1,
        help="Number of GPUs (default: 1, 0 for CPU)"
    )
    parser.add_argument(
        "--ncpu",
        type=int,
        default=4,
        help="Number of CPU threads (default: 4)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Gradio server port (default: 7860)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Gradio server host (default: 0.0.0.0)"
    )
    return parser.parse_args()


def load_models(args):
    global asr_model, vad_model, punc_model, model_kwargs
    import traceback
    
    logger.info(f"正在加载 ASR 模型: {args.asr_model}")
    logger.info(f"正在加载 VAD 模型: {args.vad_model}")
    logger.info(f"正在加载标点模型: {args.punc_model}")
    logger.info(f"设备: {args.device}, GPU数量: {args.ngpu}, CPU线程: {args.ncpu}")
    
    model_kwargs = {
        "model": args.asr_model,
        "vad_model": args.vad_model,
        "punc_model": args.punc_model,
        "device": args.device,
        "ngpu": args.ngpu,
        "ncpu": args.ncpu,
        "disable_pbar": False,
        "disable_log": False,
    }
    
    try:
        logger.info("开始加载模型（这可能需要几分钟，首次运行会自动下载模型）...")
        start_time = time.time()
        
        asr_model = AutoModel(**model_kwargs)
        
        elapsed = time.time() - start_time
        logger.info(f"模型加载完成！耗时: {elapsed:.2f}秒")
        
        return asr_model
        
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        logger.error(f"详细错误: {traceback.format_exc()}")
        raise


def parse_hotwords(
    hotword_text: str,
    hotword_file: Optional[str],
    hotword_json: str,
) -> Optional[str]:
    hotword_list = []
    
    if hotword_json and hotword_json.strip():
        try:
            parsed = json.loads(hotword_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str):
                        hotword_list.append(item)
                    elif isinstance(item, dict):
                        if "word" in item:
                            hotword_list.append(item["word"])
                        elif "hotword" in item:
                            hotword_list.append(item["hotword"])
            elif isinstance(parsed, dict):
                if "hotwords" in parsed:
                    for item in parsed["hotwords"]:
                        if isinstance(item, str):
                            hotword_list.append(item)
                        elif isinstance(item, dict) and "word" in item:
                            hotword_list.append(item["word"])
            logger.info(f"Parsed hotwords from JSON: {hotword_list}")
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse hotword JSON: {e}")
    
    if hotword_file and os.path.exists(hotword_file):
        try:
            with open(hotword_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        if line.endswith(".txt"):
                            pass
                        else:
                            hotword_list.append(line)
            logger.info(f"Loaded hotwords from file: {hotword_file}")
        except Exception as e:
            logger.warning(f"Failed to load hotword file: {e}")
    
    if hotword_text and hotword_text.strip():
        text_hotwords = [hw.strip() for hw in hotword_text.strip().split() if hw.strip()]
        hotword_list.extend(text_hotwords)
        logger.info(f"Added hotwords from text input: {text_hotwords}")
    
    hotword_list = list(dict.fromkeys(hotword_list))
    
    if not hotword_list:
        logger.info("No hotwords provided")
        return None
    
    hotword_str = " ".join(hotword_list)
    logger.info(f"Final hotwords: {hotword_list}")
    return hotword_str


def transcribe_audio(
    audio_input,
    hotword_text: str,
    hotword_file,
    hotword_json: str,
    clas_scale: float = 1.0,
    batch_size_s: float = 300.0,
    use_hotwords: bool = True,
):
    global asr_model
    
    if asr_model is None:
        return "Error: Model not loaded", "", "Error: Model not loaded", "{}"
    
    start_time = time.time()
    
    audio_path = None
    if isinstance(audio_input, tuple):
        sample_rate, audio_data = audio_input
        if isinstance(audio_data, np.ndarray):
            if len(audio_data.shape) == 2:
                audio_data = audio_data.mean(axis=1)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                import soundfile as sf
                sf.write(tmp.name, audio_data, sample_rate)
                audio_path = tmp.name
    elif isinstance(audio_input, str) and os.path.exists(audio_input):
        audio_path = audio_input
    
    if audio_path is None:
        return "Error: Invalid audio input", "", "Error: Invalid audio input", "{}"
    
    hotword = None
    if use_hotwords:
        hotword = parse_hotwords(hotword_text, hotword_file, hotword_json)
    
    generate_kwargs = {
        "input": audio_path,
        "is_final": True,
        "batch_size_s": batch_size_s,
        "sentence_timestamp": True,
    }
    
    if hotword:
        generate_kwargs["hotword"] = hotword
        generate_kwargs["clas_scale"] = clas_scale
    
    logger.info(f"Transcribing with kwargs: {generate_kwargs}")
    
    try:
        results = asr_model.generate(**generate_kwargs)
        elapsed = time.time() - start_time
        
        if not results:
            return "No transcription result", "", f"Time: {elapsed:.2f}s", "{}"
        
        result = results[0]
        text = result.get("text", "")
        sentence_info = result.get("sentence_info", [])
        
        sentences_output = []
        for sent in sentence_info:
            sent_text = sent.get("text", "")
            start = sent.get("start", 0)
            end = sent.get("end", 0)
            sentences_output.append(f"[{start:.2f}s - {end:.2f}s] {sent_text}")
        
        sentences_text = "\n".join(sentences_output) if sentences_output else text
        
        hotword_info = f"Hotwords: {hotword}" if hotword else "Hotwords: None"
        debug_info = {
            "time_elapsed": f"{elapsed:.2f}s",
            "hotwords_used": hotword if hotword else "None",
            "clas_scale": clas_scale,
        }
        
        return text, sentences_text, hotword_info, json.dumps(debug_info, ensure_ascii=False, indent=2, default=str)
    
    except Exception as e:
        logger.error(f"Transcription error: {e}", exc_info=True)
        return f"Error: {str(e)}", "", f"Error: {str(e)}", "{}"
    
    finally:
        if audio_path and isinstance(audio_input, tuple):
            try:
                os.unlink(audio_path)
            except:
                pass


def create_demo():
    with gr.Blocks(title="FunASR 语音识别 - 热词增强版") as demo:
        gr.Markdown("# FunASR 语音识别 - 热词增强版")
        gr.Markdown("支持热词（Contextual）功能的语音识别系统，可提高特定词汇的识别准确率")
        
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("## 音频输入")
                    audio_input = gr.Audio(
                        label="上传音频或录音",
                        type="filepath",
                    )
                    gr.Markdown("*支持格式：.wav, .mp3, .m4a, .flac, .ogg, .wma*")
                    audio_file = gr.File(
                        label="或上传音频文件",
                        file_types=[".wav", ".mp3", ".m4a", ".flac", ".ogg", ".wma"]
                    )
                
                with gr.Group():
                    gr.Markdown("## 热词设置")
                    gr.Markdown("*使用热词模型提高特定词汇识别率*")
                    
                    use_hotwords = gr.Checkbox(
                        label="启用热词功能",
                        value=True,
                    )
                    
                    gr.Markdown("### 热词列表（空格分隔）")
                    gr.Markdown("*例如：达摩院 魔搭 阿里云 人工智能 机器学习*")
                    hotword_text = gr.Textbox(
                        label="热词列表",
                        placeholder="例如：达摩院 魔搭 阿里云 人工智能 机器学习",
                        lines=2,
                    )
                    
                    gr.Markdown("### 热词文件上传")
                    gr.Markdown("*支持 .txt（每行一个热词）或 .json 格式*")
                    hotword_file = gr.File(
                        label="热词文件",
                        file_types=[".txt", ".json", ".text"],
                    )
                    
                    gr.Markdown("### 热词 JSON 格式")
                    gr.Markdown('*例如：`["达摩院", "魔搭", "阿里云"]` 或 `{"hotwords": ["词1", "词2"]}`*')
                    hotword_json = gr.Textbox(
                        label="JSON 格式热词",
                        placeholder='例如：["达摩院", "魔搭", "阿里云"]',
                        lines=3,
                    )
                
                with gr.Group():
                    gr.Markdown("## 高级参数")
                    
                    gr.Markdown("### 热词权重 (clas_scale)")
                    gr.Markdown("*值越大，热词识别权重越高（建议 1.0-3.0）*")
                    clas_scale = gr.Slider(
                        label="热词权重",
                        minimum=0.1,
                        maximum=10.0,
                        value=1.0,
                        step=0.1,
                    )
                    
                    gr.Markdown("### 批处理大小 (秒)")
                    gr.Markdown("*音频批处理时长（秒）*")
                    batch_size_s = gr.Slider(
                        label="批处理大小",
                        minimum=10,
                        maximum=600,
                        value=300,
                        step=10,
                    )
                
                transcribe_btn = gr.Button("开始识别", variant="primary")
            
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("## 识别结果")
                    
                    result_text = gr.Textbox(
                        label="完整文本",
                        lines=4,
                        interactive=False
                    )
                    
                    result_sentences = gr.Textbox(
                        label="分段结果（带时间戳）",
                        lines=6,
                        interactive=False
                    )
                
                with gr.Group():
                    gr.Markdown("## 调试信息")
                    
                    hotword_info = gr.Textbox(
                        label="热词使用情况",
                        interactive=False
                    )
                    
                    debug_info = gr.JSON(
                        label="详细调试信息",
                    )
        
        def on_audio_file_change(file_obj):
            if file_obj is not None:
                return file_obj.name
            return None
        
        audio_file.change(
            fn=on_audio_file_change,
            inputs=[audio_file],
            outputs=[audio_input]
        )
        
        transcribe_btn.click(
            fn=transcribe_audio,
            inputs=[
                audio_input,
                hotword_text,
                hotword_file,
                hotword_json,
                clas_scale,
                batch_size_s,
                use_hotwords,
            ],
            outputs=[
                result_text,
                result_sentences,
                hotword_info,
                debug_info,
            ]
        )
        
        gr.Markdown("""
### 使用说明

1. **热词模型要求**：请确保使用支持热词的 ASR 模型，如：
   - `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`
   
2. **热词输入方式**：
   - **文本框**：直接输入热词，多个热词用空格分隔
   - **文件上传**：上传 .txt 文件，每行一个热词；或 .json 文件
   - **JSON 格式**：支持 `["热词1", "热词2"]` 或 `{"hotwords": ["热词1", "热词2"]}`

3. **热词权重调整**：
   - `clas_scale` 参数控制热词的识别权重
   - 建议值：1.0-3.0，值越大热词权重越高
   - 如果热词识别过度（影响其他词），请降低该值

### 支持的热词模型
- `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`
- `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-pytorch`
        """)
    
    return demo


def main():
    import traceback
    import sys
    
    args = parse_args()
    
    logger.info("="*60)
    logger.info("FunASR Gradio Demo 启动中...")
    logger.info("="*60)
    logger.info(f"Python 版本: {sys.version}")
    logger.info(f"工作目录: {os.getcwd()}")
    logger.info("="*60)
    
    try:
        logger.info("步骤 1/3: 加载模型...")
        logger.info("注意: 首次运行会自动下载模型，可能需要较长时间...")
        
        load_models(args)
        
        logger.info("步骤 2/3: 创建 Gradio 界面...")
        demo = create_demo()
        
        logger.info("步骤 3/3: 启动服务...")
        logger.info(f"服务地址: http://{args.host}:{args.port}")
        logger.info(f"本地访问: http://localhost:{args.port}")
        logger.info("="*60)
        logger.info("服务已启动！按 Ctrl+C 停止服务")
        logger.info("="*60)
        
        demo.launch(
            server_name=args.host,
            server_port=args.port,
            share=False,
        )
        
    except Exception as e:
        logger.error("="*60)
        logger.error("启动失败！")
        logger.error("="*60)
        logger.error(f"错误类型: {type(e).__name__}")
        logger.error(f"错误信息: {str(e)}")
        logger.error("="*60)
        logger.error("详细堆栈:")
        logger.error(traceback.format_exc())
        logger.error("="*60)
        logger.error("可能的解决方案:")
        logger.error("1. 检查网络连接（模型需要从 ModelScope/HuggingFace 下载）")
        logger.error("2. 确保有足够的磁盘空间（模型文件较大）")
        logger.error("3. 尝试使用代理或国内镜像源")
        logger.error("4. 检查依赖是否正确安装: pip install gradio numpy soundfile")
        logger.error("="*60)
        sys.exit(1)


if __name__ == "__main__":
    main()
