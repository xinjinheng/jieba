#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试jieba增强功能的基本示例
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jieba

print("=== 测试基本jieba分词 ===")
try:
    text = "我爱中国"
    result = list(jieba.cut(text))
    print(f"✓ 基本分词成功: {result}")
except Exception as e:
    print(f"✗ 基本分词失败: {e}")
    import traceback
    traceback.print_exc()

print("\n=== 测试多模态分词 ===")
try:
    # 创建基础分词器
    base_tok = jieba.Tokenizer()
    
    # 导入多模态分词器
    from jieba.multimodal import MultimodalTokenizer
    mm_tok = MultimodalTokenizer(base_tok)
    
    # 测试OCR文本
    ocr_text = "这是一?张图片上的文字，可?能有识别错误！"
    ocr_result = list(mm_tok.cut(ocr_text))
    print(f"✓ OCR文本分词成功: {ocr_result}")
    
    # 测试ASR文本
    asr_text = "嗯，这个问题呢，我觉得应该这样解决啊"
    asr_result = list(mm_tok.cut(asr_text))
    print(f"✓ ASR文本分词成功: {asr_result}")
    
except Exception as e:
    print(f"✗ 多模态分词失败: {e}")
    import traceback
    traceback.print_exc()

print("\n=== 测试因果歧义消解 ===")
try:
    from jieba.causal_disambiguation import CausalDisambiguation
    causal_tok = CausalDisambiguation(jieba.Tokenizer())
    
    ambiguous_text = "结婚的和尚未结婚的"
    causal_result = causal_tok.cut(ambiguous_text)
    print(f"✓ 因果歧义消解成功: {causal_result}")
    
except Exception as e:
    print(f"✗ 因果歧义消解失败: {e}")
    import traceback
    traceback.print_exc()

print("\n=== 测试低资源语言分词 ===")
try:
    from jieba.low_resource import LowResourceLanguageTokenizer
    lr_tok = LowResourceLanguageTokenizer(jieba.Tokenizer(), language='tibetan')
    
    tibetan_text = "བོད་སྐད་གསུང་རྒྱས་ཀྱི་གྲུ་གར་"
    lr_result = list(lr_tok.cut(tibetan_text))
    print(f"✓ 低资源语言分词成功: {lr_result}")
    
except Exception as e:
    print(f"✗ 低资源语言分词失败: {e}")
    import traceback
    traceback.print_exc()

print("\n=== 所有测试完成 ===")
