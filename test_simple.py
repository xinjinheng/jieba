import sys
import os

# 将当前目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jieba

# 测试基本分词功能
print("测试基本分词功能:")
text = "这是一个测试句子"
seg_list = jieba.cut(text)
print(f"分词结果: {list(seg_list)}")

# 测试过滤功能
print("\n测试过滤功能:")

# 设置禁止词
jieba.set_filter_rules(deny_words={"测试"})

# 启用过滤
jieba.enable_filter()
seg_list = jieba.cut(text)
print(f"过滤后分词结果: {list(seg_list)}")

# 禁用过滤
jieba.disable_filter()
seg_list = jieba.cut(text)
print(f"禁用过滤后分词结果: {list(seg_list)}")