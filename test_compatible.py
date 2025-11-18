#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function

import jieba
print("jieba imported")

from jieba.multimodal import MultimodalTokenizer
print("MultimodalTokenizer imported")

from jieba.causal_disambiguation import CausalDisambiguation
print("CausalDisambiguation imported")

from jieba.low_resource import LowResourceLanguageTokenizer
print("LowResourceLanguageTokenizer imported")

print("All imports successful")

# 简单测试功能
print("\n=== Testing basic functionality ===")

try:
    # 测试多模态分词
    mm_tokenizer = MultimodalTokenizer(jieba.Tokenizer())
    print("✓ MultimodalTokenizer instantiated")
    
    result = mm_tokenizer.lcut("这是一段测试文本", modality='text')
    print("✓ Multimodal tokenization works")
    print("  Result:", result)
    
    # 测试因果歧义消解
    causal_tokenizer = CausalDisambiguation(jieba.Tokenizer())
    print("✓ CausalDisambiguation instantiated")
    
    result = causal_tokenizer.lcut("因为下雨所以地面湿了")
    print("✓ Causal disambiguation works")
    print("  Result:", result)
    
    # 测试低资源语言分词
    lr_tokenizer = LowResourceLanguageTokenizer(jieba.Tokenizer(), language='tibetan')
    print("✓ LowResourceLanguageTokenizer instantiated")
    
    result = lr_tokenizer.lcut("བོད་སྐད་ལ་སྐད་བཅོས་")
    print("✓ Low resource language tokenization works")
    print("  Result:", result)
    
    print("\n=== All tests passed ===")
    
except Exception as e:
    print("✗ Error during testing:", str(e))
    import traceback
    traceback.print_exc()
