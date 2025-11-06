# 增强型jieba分词系统演示

import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_jieba import EnhancedJieba, cut

# 初始化增强型jieba分词系统
config = {
    'knowledge_graph': {
        'supported_domains': ['medical', 'legal', 'technology']
    },
    'multimodal': {
        'modal_weights': {
            'text': 0.5,
            'image': 0.3,
            'speech': 0.2
        }
    },
    'rl_decoder': {
        'gamma': 0.99,
        'epsilon': 0.2
    },
    'conflict_resolver': {
        'case_library_path': 'data/case_library.pkl'
    },
    'causal_disambiguation': {
        'causal_rules_path': 'data/causal_rules.pkl'
    },
    'cross_language': {
        'supported_languages': ['zh', 'en', 'ja', 'ko']
    }
}

enhanced_jieba = EnhancedJieba(config)

print("=== 增强型jieba分词系统演示 ===")

# 1. 基础分词演示
print("\n1. 基础分词演示")
sentence1 = "我爱自然语言处理"
result1 = list(cut(sentence1))
print(f"输入: {sentence1}")
print(f"输出: {result1}")

# 2. 领域知识增强分词演示
print("\n2. 领域知识增强分词演示")
sentence2 = "糖尿病患者需要服用阿司匹林"
result2 = list(cut(sentence2, domain='medical'))
print(f"输入: {sentence2}")
print(f"输出: {result2}")

# 3. 歧义消解演示
print("\n3. 歧义消解演示")
sentence3 = "乒乓球拍卖完了"
result3 = list(cut(sentence3, domain='sports'))
print(f"输入: {sentence3}")
print(f"体育领域输出: {result3}")

result3_business = list(cut(sentence3, domain='business'))
print(f"商业领域输出: {result3_business}")

# 4. 多义实体消歧演示
print("\n4. 多义实体消歧演示")
sentence4 = "苹果公司发布了新手机"
result4 = list(cut(sentence4, domain='technology'))
print(f"输入: {sentence4}")
print(f"技术领域输出: {result4}")

result4_food = list(cut("我喜欢吃苹果", domain='general'))
print(f"通用领域输出: {result4_food}")

# 5. 跨语言分词演示
print("\n5. 跨语言分词演示")
sentence5 = "Huawei is a leading technology company"
result5 = list(cut(sentence5, language='en'))
print(f"英文输入: {sentence5}")
print(f"输出: {result5}")

# 6. 自定义词添加演示
print("\n6. 自定义词添加演示")
sentence6 = "深度学习是人工智能的一个分支"
result6_before = list(cut(sentence6))
print(f"添加前: {result6_before}")

cut.add_word("深度学习", freq=100, tag='n', domain='technology')
result6_after = list(cut(sentence6))
print(f"添加后: {result6_after}")

print("\n=== 演示结束 ===")
print("增强型jieba分词系统融合了多模态知识增强、领域知识图谱、因果推理等技术，")
print("能够在跨模态场景下显著提升分词准确率，满足不同领域的分词需求。")
