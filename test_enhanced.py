#!/usr/bin/env python
# -*- coding: utf-8 -*-

import jieba

# 测试1: 多模态分词
print("=== 测试多模态分词 ===")
# 创建多模态分词器
mm_tokenizer = jieba.MultimodalTokenizer()

# 测试OCR文本（包含特殊符号）
ocr_text = "这是一段OCR识别的文本，可能包含一些@#$%^&*()特殊符号"
print(f"OCR文本: {ocr_text}")
print(f"分词结果: {'/'.join(mm_tokenizer.lcut(ocr_text))}")

# 测试ASR文本（包含语气词）
asr_text = "嗯，今天天气真不错啊，我们出去散步吧"
print(f"ASR文本: {asr_text}")
print(f"分词结果: {'/'.join(mm_tokenizer.lcut(asr_text))}")

# 测试代码文本（包含编程语言符号）
code_text = "def hello():
    print('Hello World!')
return 0"
print(f"代码文本: {code_text}")
print(f"分词结果: {'/'.join(mm_tokenizer.lcut(code_text))}")

# 测试2: 因果推断歧义消解
print("\n=== 测试因果推断歧义消解 ===")
# 创建因果分词器
causal_tokenizer = jieba.CausalTokenizer()

# 测试歧义句子
ambiguous_text = "结婚的和尚未结婚的"
print(f"歧义句子: {ambiguous_text}")
print(f"分词结果: {'/'.join(causal_tokenizer.lcut(ambiguous_text))}")

# 测试包含因果关系的句子
causal_text = "因为下雨，所以地面湿了"
print(f"因果句子: {causal_text}")
print(f"分词结果: {'/'.join(causal_tokenizer.lcut(causal_text))}")

# 测试3: 低资源语言分词
print("\n=== 测试低资源语言分词 ===")
# 创建低资源语言分词器（藏语）
tibetan_tokenizer = jieba.LowResourceTokenizer(language='tibetan')

# 测试藏语文本
tibetan_text = "བོད་སྐད་ལ་སྐད་བཅོས་འདི་ནི་བྱེད་རྒྱུ་ཡིན"
print(f"藏语文本: {tibetan_text}")
print(f"分词结果: {'/'.join(tibetan_tokenizer.lcut(tibetan_text))}")

# 创建低资源语言分词器（维吾尔语）
uyghur_tokenizer = jieba.LowResourceTokenizer(language='uyghur')

# 测试维吾尔语文本
uyghur_text = "ئۇيغۇرچە ئېغىز سۆز يېزىش"
print(f"维吾尔语文本: {uyghur_text}")
print(f"分词结果: {'/'.join(uyghur_tokenizer.lcut(uyghur_text))}")

print("\n=== 所有测试完成 ===")