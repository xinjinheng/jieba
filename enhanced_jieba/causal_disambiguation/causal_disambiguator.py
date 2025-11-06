# 基于因果推理的歧义消解分词框架实现

import logging
import numpy as np
from typing import List, Dict, Any, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)

class CausalDisambiguator:
    """基于因果推理的歧义消解分词框架"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化因果歧义消解器
        
        Args:
            config: 配置参数
        """
        self.config = config
        self.causal_rules = []  # 因果规则库
        self.ambiguity_phrases = set()  # 歧义短语集合
        
        # 加载因果规则库
        self.load_causal_rules()
        
        logger.info("Causal disambiguator initialized with %d rules.", len(self.causal_rules))
    
    def load_causal_rules(self):
        """加载因果规则库"""
        # 这里加载因果规则库数据
        # 实际实现中需要构建≥1万条规则
        
        # 示例：添加一些模拟因果规则
        self.causal_rules = [
            {
                'phrase': '乒乓球拍卖完了',
                'ambiguous_cuts': [['乒乓球拍', '卖', '完', '了'], ['乒乓球', '拍卖', '完', '了']],
                'causal_features': {
                    'context_verb': {
                        '卖': {'effect': '乒乓球拍', 'strength': 0.8},
                        '拍卖': {'effect': '乒乓球', 'strength': 0.9}
                    }
                }
            },
            {
                'phrase': '苹果',
                'ambiguous_cuts': [['苹果'], ['苹', '果']],
                'causal_features': {
                    'domain': {
                        'technology': {'effect': '苹果', 'strength': 0.9},
                        'food': {'effect': '苹果', 'strength': 0.8}
                    }
                }
            },
            {
                'phrase': '银行',
                'ambiguous_cuts': [['银行'], ['银', '行']],
                'causal_features': {
                    'context_noun': {
                        '钱': {'effect': '银行', 'strength': 0.9},
                        '河': {'effect': '银行', 'strength': 0.8}
                    }
                }
            }
        ]
        
        # 提取所有歧义短语
        for rule in self.causal_rules:
            self.ambiguity_phrases.add(rule['phrase'])
    
    def disambiguate(self, sentence: str, candidates: List[List[str]]) -> List[List[str]]:
        """歧义消解
        
        Args:
            sentence: 输入文本
            candidates: 候选分词结果列表
        
        Returns:
            消解后的候选分词结果列表
        """
        if not candidates:
            return []
        
        # 检查是否存在歧义短语
        has_ambiguity = any(phrase in sentence for phrase in self.ambiguity_phrases)
        if not has_ambiguity:
            return candidates
        
        # 生成因果强度矩阵
        causal_matrix = self.generate_causal_matrix(sentence, candidates)
        
        # 反事实推理筛选最佳候选
        resolved_candidates = self.counterfactual_reasoning(sentence, candidates, causal_matrix)
        
        return resolved_candidates
    
    def generate_causal_matrix(self, sentence: str, candidates: List[List[str]]) -> np.ndarray:
        """生成因果强度矩阵
        
        Args:
            sentence: 输入文本
            candidates: 候选分词结果列表
        
        Returns:
            因果强度矩阵
        """
        num_candidates = len(candidates)
        causal_matrix = np.zeros((num_candidates, num_candidates))
        
        for i in range(num_candidates):
            for j in range(num_candidates):
                if i == j:
                    causal_matrix[i][j] = 1.0
                else:
                    # 计算两个候选之间的因果强度
                    strength = self._calculate_causal_strength(sentence, candidates[i], candidates[j])
                    causal_matrix[i][j] = strength
        
        return causal_matrix
    
    def _calculate_causal_strength(self, sentence: str, candidate1: List[str], candidate2: List[str]) -> float:
        """计算两个候选分词结果之间的因果强度
        
        Args:
            sentence: 输入文本
            candidate1: 第一个候选分词结果
            candidate2: 第二个候选分词结果
        
        Returns:
            因果强度
        """
        # 简单的实现，基于规则匹配
        # 实际实现中需要使用LSTM+CRF模型捕捉因果关联特征
        strength = 0.0
        
        for rule in self.causal_rules:
            if rule['phrase'] in sentence:
                for feature_type, features in rule['causal_features'].items():
                    for feature, effect in features.items():
                        if feature in sentence:
                            if effect in candidate1 and effect not in candidate2:
                                strength += effect['strength']
                            elif effect in candidate2 and effect not in candidate1:
                                strength -= effect['strength']
        
        return max(0.0, min(1.0, strength))
    
    def counterfactual_reasoning(self, sentence: str, candidates: List[List[str]], causal_matrix: np.ndarray) -> List[List[str]]:
        """反事实推理引擎
        
        Args:
            sentence: 输入文本
            candidates: 候选分词结果列表
            causal_matrix: 因果强度矩阵
        
        Returns:
            消解后的候选分词结果列表
        """
        if not candidates:
            return []
        
        # 计算每个候选的因果一致性得分
        candidate_scores = []
        
        for i, candidate in enumerate(candidates):
            # 计算因果一致性得分
            consistency_score = np.mean(causal_matrix[i])
            candidate_scores.append((consistency_score, candidate))
        
        # 按得分降序排序
        candidate_scores.sort(key=lambda x: x[0], reverse=True)
        
        # 返回得分最高的前几个候选
        return [candidate for score, candidate in candidate_scores[:3]]
    
    def add_causal_rule(self, rule: Dict[str, Any]):
        """添加新的因果规则
        
        Args:
            rule: 新的因果规则
        """
        self.causal_rules.append(rule)
        if 'phrase' in rule:
            self.ambiguity_phrases.add(rule['phrase'])
    
    def update_causal_graph(self, error_cases: List[Dict[str, Any]]):
        """更新因果图拓扑结构
        
        Args:
            error_cases: 用户反馈的错误案例
        """
        # 这里使用PC算法更新因果图拓扑结构
        # 实际实现中需要使用结构学习算法
        logger.info("Updating causal graph with %d error cases.", len(error_cases))
