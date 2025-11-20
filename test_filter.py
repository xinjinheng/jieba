#!/usr/bin/env python
# -*- coding: utf-8 -*- 

import sys
import os

# 将当前目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jieba
import jieba.posseg as pseg

print("=== 测试分词过滤功能 ===")

# 设置过滤规则
jieba.set_filter_rules(deny_words=["的", "在", "是"], deny_pos=["x", "p"])

# 启用过滤
jieba.enable_filter()

sentence = "我是在北京市的朝阳区工作的工程师"
words = list(jieba.cut(sentence))
print(f"分词结果 (过滤后): {words}")

# 禁用过滤
jieba.disable_filter()
words = list(jieba.cut(sentence))
print(f"分词结果 (未过滤): {words}")

print("\n=== 测试词性标注过滤功能 ===")

# 设置过滤规则
pseg.set_filter_rules(allow_pos=["n", "v"], deny_words=["的"])

# 启用过滤
pseg.enable_filter()

words = list(pseg.cut(sentence))
print(f"词性标注结果 (过滤后): {[(w.word, w.flag) for w in words]}")

# 禁用过滤
pseg.disable_filter()
words = list(pseg.cut(sentence))
print(f"词性标注结果 (未过滤): {[(w.word, w.flag) for w in words]}")

print("\n=== 测试搜索分词过滤功能 ===")

# 启用过滤
jieba.enable_filter()
words = list(jieba.cut_for_search(sentence))
print(f"搜索分词结果 (过滤后): {words}")

# 禁用过滤
jieba.disable_filter()
words = list(jieba.cut_for_search(sentence))
print(f"搜索分词结果 (未过滤): {words}")

print("\n=== 测试自定义过滤规则 ===")

# 设置自定义过滤规则
jieba.set_filter_rules(deny_words=["北京", "工程师"], allow_pos=["n"])

# 启用过滤
jieba.enable_filter()
words = list(jieba.cut(sentence))
print(f"自定义过滤结果: {words}")

# 重置过滤规则
jieba.set_filter_rules()
jieba.disable_filter()