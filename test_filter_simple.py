# -*- coding: utf-8 -*- 
import sys
import os

# 将当前目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jieba
import jieba.posseg as pseg

# 测试基本分词功能
print("=== 测试基本分词功能 ===")
text = "这是一个测试句子，包含一些需要过滤的内容。"
seg_list = list(jieba.cut(text))
print(f"原始分词结果: {seg_list}")

# 测试过滤功能
print("\n=== 测试过滤功能 ===")

# 设置禁止词
jieba.set_filter_rules(deny_words={"测试"})

# 启用过滤
jieba.enable_filter()
seg_list = list(jieba.cut(text))
print(f"过滤后分词结果: {seg_list}")

# 禁用过滤
jieba.disable_filter()
seg_list = list(jieba.cut(text))
print(f"禁用过滤后分词结果: {seg_list}")

# 测试词性标注过滤功能
print("\n=== 测试词性标注过滤功能 ===")

# 设置允许词性
pseg.set_filter_rules(allow_pos={"n", "v"})

# 启用过滤
pseg.enable_filter()

# 词性标注测试
words = list(pseg.cut(text))
filtered_words = [(word.word, word.flag) for word in words]
print(f"过滤后词性标注结果: {filtered_words}")

# 测试搜索分词过滤功能
print("\n=== 测试搜索分词过滤功能 ===")

# 设置禁止词
jieba.set_filter_rules(deny_words={"测试"})

# 启用过滤
jieba.enable_filter()

# 搜索分词测试
seg_list = list(jieba.cut_for_search(text))
print(f"过滤后搜索分词结果: {seg_list}")