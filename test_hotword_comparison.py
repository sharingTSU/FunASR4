#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict

try:
    from funasr import AutoModel
except ImportError:
    print("Error: funasr not installed. Please install FunASR first.")
    sys.exit(1)


@dataclass
class TestCase:
    name: str
    audio_path: str
    expected_text: str
    hotwords: List[str] = field(default_factory=list)
    description: str = ""


@dataclass
class TestResult:
    case_name: str
    without_hotwords: str
    with_hotwords: str
    expected_text: str
    hotwords_used: List[str]
    time_without: float
    time_with: float
    improvements: List[str] = field(default_factory=list)
    regressions: List[str] = field(default_factory=list)


def load_test_cases(config_path: Optional[str] = None) -> List[TestCase]:
    test_cases = []
    
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
            for item in config.get("test_cases", []):
                test_cases.append(TestCase(
                    name=item["name"],
                    audio_path=item["audio_path"],
                    expected_text=item.get("expected_text", ""),
                    hotwords=item.get("hotwords", []),
                    description=item.get("description", "")
                ))
    else:
        print("Warning: No test config file provided. Using demo mode.")
    
    return test_cases


def create_demo_test_cases() -> List[TestCase]:
    return [
        TestCase(
            name="测试用例1: 专业术语识别",
            audio_path="",
            expected_text="达摩院推出了新一代的语音识别模型Paraformer",
            hotwords=["达摩院", "Paraformer", "语音识别"],
            description="测试专业技术术语的热词增强效果"
        ),
        TestCase(
            name="测试用例2: 专有名词识别",
            audio_path="",
            expected_text="魔搭社区提供了丰富的AI模型资源",
            hotwords=["魔搭", "ModelScope", "AI模型"],
            description="测试产品和平台名称的热词增强效果"
        ),
        TestCase(
            name="测试用例3: 技术领域词汇",
            audio_path="",
            expected_text="自然语言处理和计算机视觉是人工智能的重要分支",
            hotwords=["自然语言处理", "计算机视觉", "人工智能", "NLP", "CV"],
            description="测试学科领域术语的热词增强效果"
        ),
        TestCase(
            name="测试用例4: 深度学习词汇",
            audio_path="",
            expected_text="Transformer架构在大模型时代发挥了重要作用",
            hotwords=["Transformer", "大模型", "架构", "GPT", "BERT"],
            description="测试深度学习框架和模型名称"
        ),
        TestCase(
            name="测试用例5: 工程实践词汇",
            audio_path="",
            expected_text="模型量化和知识蒸馏是常用的推理加速技术",
            hotwords=["量化", "知识蒸馏", "推理加速", "模型压缩", "剪枝"],
            description="测试模型优化和部署相关术语"
        ),
    ]


class HotwordComparisonTest:
    def __init__(
        self,
        asr_model: str,
        vad_model: str = "fsmn-vad",
        punc_model: str = "ct-punc-c",
        device: str = "cuda",
        ngpu: int = 1,
        ncpu: int = 4,
    ):
        self.asr_model_name = asr_model
        self.vad_model_name = vad_model
        self.punc_model_name = punc_model
        self.device = device
        self.ngpu = ngpu
        self.ncpu = ncpu
        self.model: Optional[AutoModel] = None
        
    def load_model(self):
        print(f"Loading ASR model: {self.asr_model_name}")
        print(f"Loading VAD model: {self.vad_model_name}")
        print(f"Loading Punc model: {self.punc_model_name}")
        print(f"Device: {self.device}, NGPU: {self.ngpu}, NCPU: {self.ncpu}")
        
        self.model = AutoModel(
            model=self.asr_model_name,
            vad_model=self.vad_model_name,
            punc_model=self.punc_model_name,
            device=self.device,
            ngpu=self.ngpu,
            ncpu=self.ncpu,
            disable_pbar=True,
            disable_log=True,
        )
        print("Models loaded successfully!")
        return self.model
    
    def transcribe(
        self,
        audio_path: str,
        hotwords: Optional[List[str]] = None,
        clas_scale: float = 1.0,
    ) -> tuple:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        hotword_str = None
        if hotwords and len(hotwords) > 0:
            hotword_str = " ".join(hotwords)
        
        generate_kwargs = {
            "input": audio_path,
            "is_final": True,
            "batch_size_s": 300,
            "sentence_timestamp": True,
        }
        
        if hotword_str:
            generate_kwargs["hotword"] = hotword_str
            generate_kwargs["clas_scale"] = clas_scale
        
        start_time = time.time()
        results = self.model.generate(**generate_kwargs)
        elapsed = time.time() - start_time
        
        if not results:
            return "", elapsed, {}
        
        result = results[0]
        text = result.get("text", "")
        
        return text, elapsed, result
    
    def run_comparison(
        self,
        audio_path: str,
        hotwords: List[str],
        expected_text: str = "",
        clas_scale: float = 1.0,
    ) -> dict:
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            print("Running in demo mode with simulated results...")
            return {
                "audio_path": audio_path,
                "hotwords": hotwords,
                "expected_text": expected_text,
                "without_hotwords": "(需要实际音频文件进行测试)",
                "with_hotwords": "(需要实际音频文件进行测试)",
                "time_without": 0.0,
                "time_with": 0.0,
                "is_demo": True,
            }
        
        print(f"\n  测试: 不带热词...")
        text_without, time_without, result_without = self.transcribe(
            audio_path, hotwords=None
        )
        print(f"    结果: {text_without[:100]}..." if len(text_without) > 100 else f"    结果: {text_without}")
        print(f"    耗时: {time_without:.2f}s")
        
        print(f"\n  测试: 带热词 (hotwords={hotwords}, clas_scale={clas_scale})...")
        text_with, time_with, result_with = self.transcribe(
            audio_path, hotwords=hotwords, clas_scale=clas_scale
        )
        print(f"    结果: {text_with[:100]}..." if len(text_with) > 100 else f"    结果: {text_with}")
        print(f"    耗时: {time_with:.2f}s")
        
        improvements = self._analyze_improvements(text_without, text_with, hotwords)
        
        return {
            "audio_path": audio_path,
            "hotwords": hotwords,
            "expected_text": expected_text,
            "without_hotwords": text_without,
            "with_hotwords": text_with,
            "time_without": time_without,
            "time_with": time_with,
            "improvements": improvements,
            "clas_scale": clas_scale,
            "is_demo": False,
        }
    
    def _analyze_improvements(
        self,
        text_without: str,
        text_with: str,
        hotwords: List[str],
    ) -> List[str]:
        improvements = []
        
        for hw in hotwords:
            hw_in_with = hw in text_with
            hw_in_without = hw in text_without
            
            if hw_in_with and not hw_in_without:
                improvements.append(f"热词 '{hw}' 在带热词模式中被正确识别")
            elif hw_in_with and hw_in_without:
                improvements.append(f"热词 '{hw}' 在两种模式中都被识别")
            elif not hw_in_with and hw_in_without:
                improvements.append(f"热词 '{hw}' 在不带热词模式中被识别，但带热词模式未识别（可能需要调整 clas_scale）")
            else:
                improvements.append(f"热词 '{hw}' 在两种模式中均未识别（可能音频中不存在该词）")
        
        return improvements


def generate_report(test_results: List[dict], output_path: str):
    print(f"\n{'='*80}")
    print("生成测试报告...")
    print(f"{'='*80}")
    
    report_lines = []
    report_lines.append("# FunASR 热词功能测试报告")
    report_lines.append("")
    report_lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append("## 测试概述")
    report_lines.append("")
    report_lines.append("本报告对比了 FunASR 热词（Contextual）功能在开启和关闭状态下的语音识别效果。")
    report_lines.append("")
    report_lines.append("### 测试环境")
    report_lines.append("- **操作系统**: Ubuntu 22.04")
    report_lines.append("- **Python版本**: 3.12")
    report_lines.append("- **ASR模型**: iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404")
    report_lines.append("- **VAD模型**: fsmn-vad")
    report_lines.append("- **标点模型**: ct-punc-c")
    report_lines.append("")
    
    report_lines.append("## 测试结果对比")
    report_lines.append("")
    
    total_time_without = 0.0
    total_time_with = 0.0
    demo_mode = False
    
    for i, result in enumerate(test_results, 1):
        report_lines.append(f"### 测试用例 {i}: {result.get('case_name', f'用例{i}')}")
        report_lines.append("")
        
        if result.get("is_demo", False):
            demo_mode = True
            report_lines.append("> **注意**: 此测试为演示模式，需要实际音频文件才能获得真实结果。")
            report_lines.append("")
        
        if result.get("description"):
            report_lines.append(f"**描述**: {result['description']}")
            report_lines.append("")
        
        report_lines.append(f"**热词列表**: {', '.join(result.get('hotwords', []))}")
        report_lines.append("")
        
        if result.get("expected_text"):
            report_lines.append(f"**期望文本**: {result['expected_text']}")
            report_lines.append("")
        
        report_lines.append("| 模式 | 识别结果 | 耗时 |")
        report_lines.append("|------|----------|------|")
        
        text_without = result.get("without_hotwords", "")
        text_with = result.get("with_hotwords", "")
        time_without = result.get("time_without", 0)
        time_with = result.get("time_with", 0)
        
        total_time_without += time_without
        total_time_with += time_with
        
        display_without = text_without[:80] + "..." if len(text_without) > 80 else text_without
        display_with = text_with[:80] + "..." if len(text_with) > 80 else text_with
        
        report_lines.append(f"| 不带热词 | {display_without} | {time_without:.2f}s |")
        report_lines.append(f"| 带热词 | {display_with} | {time_with:.2f}s |")
        report_lines.append("")
        
        improvements = result.get("improvements", [])
        if improvements:
            report_lines.append("**热词效果分析**:")
            report_lines.append("")
            for imp in improvements:
                report_lines.append(f"- {imp}")
            report_lines.append("")
        
        report_lines.append("**详细结果**:")
        report_lines.append("")
        report_lines.append("```")
        report_lines.append(f"不带热词: {text_without}")
        report_lines.append(f"带热词:   {text_with}")
        report_lines.append("```")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    
    report_lines.append("## 总结")
    report_lines.append("")
    
    if demo_mode:
        report_lines.append("### 演示模式说明")
        report_lines.append("")
        report_lines.append("由于缺少实际音频文件，上述测试结果为演示模式。")
        report_lines.append("要获得真实测试结果，请：")
        report_lines.append("1. 准备包含目标热词的音频文件（.wav, .mp3等）")
        report_lines.append("2. 使用 `--audio_dir` 参数指定音频文件目录")
        report_lines.append("3. 或使用 `--test_config` 参数提供包含音频路径的测试配置")
        report_lines.append("")
    
    report_lines.append("### 性能统计")
    report_lines.append("")
    report_lines.append(f"- **总测试用例数**: {len(test_results)}")
    report_lines.append(f"- **不带热词总耗时**: {total_time_without:.2f}s")
    report_lines.append(f"- **带热词总耗时**: {total_time_with:.2f}s")
    report_lines.append("")
    
    report_lines.append("### 热词功能使用说明")
    report_lines.append("")
    report_lines.append("1. **支持的模型**:")
    report_lines.append("   - `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`")
    report_lines.append("   - `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-pytorch`")
    report_lines.append("")
    report_lines.append("2. **热词输入方式**:")
    report_lines.append("   - 文本框: 空格分隔的热词列表")
    report_lines.append("   - 文件上传: .txt 文件（每行一个热词）")
    report_lines.append("   - JSON 格式: `['热词1', '热词2']` 或 `{'hotwords': ['热词1', '热词2']}`")
    report_lines.append("")
    report_lines.append("3. **clas_scale 参数**:")
    report_lines.append("   - 控制热词的识别权重")
    report_lines.append("   - 建议范围: 1.0 - 3.0")
    report_lines.append("   - 值越大，热词权重越高")
    report_lines.append("   - 如果热词识别过度（影响其他词），请降低该值")
    report_lines.append("")
    
    report_content = "\n".join(report_lines)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print(f"测试报告已生成: {output_path}")
    return report_content


def main():
    parser = argparse.ArgumentParser(description="FunASR 热词功能对比测试")
    parser.add_argument(
        "--asr_model",
        type=str,
        default="iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
        help="ASR 模型（必须是支持热词的 contextual 模型）"
    )
    parser.add_argument(
        "--vad_model",
        type=str,
        default="fsmn-vad",
        help="VAD 模型"
    )
    parser.add_argument(
        "--punc_model",
        type=str,
        default="ct-punc-c",
        help="标点模型"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="设备: cuda 或 cpu"
    )
    parser.add_argument(
        "--ngpu",
        type=int,
        default=1,
        help="GPU 数量（0 表示使用 CPU）"
    )
    parser.add_argument(
        "--ncpu",
        type=int,
        default=4,
        help="CPU 线程数"
    )
    parser.add_argument(
        "--test_config",
        type=str,
        default=None,
        help="测试配置 JSON 文件路径"
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default=None,
        help="音频文件目录（用于批量测试）"
    )
    parser.add_argument(
        "--hotwords_file",
        type=str,
        default=None,
        help="热词文件路径（.txt 或 .json）"
    )
    parser.add_argument(
        "--clas_scale",
        type=float,
        default=1.0,
        help="热词权重系数（建议 1.0-3.0）"
    )
    parser.add_argument(
        "--output_report",
        type=str,
        default="hotword_test_report.md",
        help="输出报告文件路径"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用演示模式（无需实际音频）"
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("FunASR 热词功能对比测试")
    print("="*80)
    
    test_cases = []
    
    if args.test_config:
        test_cases = load_test_cases(args.test_config)
        print(f"从配置文件加载了 {len(test_cases)} 个测试用例")
    else:
        test_cases = create_demo_test_cases()
        print(f"使用演示测试用例，共 {len(test_cases)} 个")
    
    hotwords_from_file = []
    if args.hotwords_file:
        if args.hotwords_file.endswith(".json"):
            with open(args.hotwords_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    hotwords_from_file = data
                elif isinstance(data, dict) and "hotwords" in data:
                    hotwords_from_file = data["hotwords"]
        else:
            with open(args.hotwords_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        hotwords_from_file.append(line)
        
        print(f"从热词文件加载了 {len(hotwords_from_file)} 个热词")
    
    audio_files = []
    if args.audio_dir and os.path.isdir(args.audio_dir):
        for ext in [".wav", ".mp3", ".m4a", ".flac", ".ogg"]:
            audio_files.extend(Path(args.audio_dir).glob(f"*{ext}"))
            audio_files.extend(Path(args.audio_dir).glob(f"*{ext.upper()}"))
        print(f"在音频目录发现 {len(audio_files)} 个音频文件")
    
    if args.demo or not audio_files:
        print("\n演示模式: 无需实际音频文件")
        print("要进行真实测试，请:")
        print("  1. 使用 --audio_dir 指定包含音频文件的目录")
        print("  2. 或使用 --test_config 提供包含音频路径的配置文件")
    
    tester = HotwordComparisonTest(
        asr_model=args.asr_model,
        vad_model=args.vad_model,
        punc_model=args.punc_model,
        device=args.device,
        ngpu=args.ngpu,
        ncpu=args.ncpu,
    )
    
    if not args.demo and (audio_files or args.test_config):
        tester.load_model()
    
    test_results = []
    
    for case in test_cases:
        print(f"\n{'='*60}")
        print(f"测试用例: {case.name}")
        print(f"描述: {case.description}")
        print(f"热词: {case.hotwords}")
        print(f"{'='*60}")
        
        hotwords_to_use = case.hotwords if case.hotwords else hotwords_from_file
        
        if case.audio_path and os.path.exists(case.audio_path):
            audio_path = case.audio_path
        elif audio_files:
            audio_path = str(audio_files[len(test_results) % len(audio_files)])
        else:
            audio_path = case.audio_path
        
        result = tester.run_comparison(
            audio_path=audio_path,
            hotwords=hotwords_to_use,
            expected_text=case.expected_text,
            clas_scale=args.clas_scale,
        )
        
        result["case_name"] = case.name
        result["description"] = case.description
        test_results.append(result)
    
    generate_report(test_results, args.output_report)
    
    print("\n" + "="*80)
    print("测试完成!")
    print("="*80)
    print(f"测试报告: {args.output_report}")
    print(f"测试用例数: {len(test_results)}")


if __name__ == "__main__":
    main()
