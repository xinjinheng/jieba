# 基于强化学习的分词决策模型实现

import logging
import numpy as np
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)

class RLTokenizer:
    """基于强化学习的分词决策模型，使用PPO算法优化切分策略"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化强化学习分词器
        
        Args:
            config: 配置参数
        """
        self.config = config
        self.dictionary = defaultdict(int)  # 分词词典
        self.kg_entity_link_prob = defaultdict(float)  # 知识图谱实体链接概率
        
        # PPO算法参数
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 0.2  # PPO裁剪参数
        self.lr = 0.001  # 学习率
        self.ppo_epochs = 4  # PPO训练轮数
        
        # 加载基础词典
        self.load_dict()
        
        logger.info("RL tokenizer initialized.")
    
    def load_dict(self):
        """加载基础分词词典"""
        # 加载jieba的基础词典
        import jieba
        jieba_dict_path = jieba.__file__.replace('__init__.py', 'dict.txt')
        
        with open(jieba_dict_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(' ')
                if len(parts) >= 2:
                    word = parts[0]
                    freq = int(parts[1])
                    self.dictionary[word] = freq
    
    def generate_candidates(self, sentence: str, kg_entities: List[Dict[str, Any]], multimodal_features: Dict[str, Any]) -> List[List[str]]:
        """生成候选分词结果
        
        Args:
            sentence: 输入文本
            kg_entities: 知识图谱实体列表
            multimodal_features: 多模态特征
        
        Returns:
            候选分词结果列表
        """
        candidates = []
        
        # 1. 基于词典的最大匹配法
        candidates.append(self.max_match_cut(sentence))
        
        # 2. 基于知识图谱实体的分词
        candidates.append(self.kg_based_cut(sentence, kg_entities))
        
        # 3. 基于多模态特征的分词
        candidates.append(self.multimodal_based_cut(sentence, multimodal_features))
        
        # 去重
        unique_candidates = []
        seen = set()
        for candidate in candidates:
            candidate_tuple = tuple(candidate)
            if candidate_tuple not in seen:
                seen.add(candidate_tuple)
                unique_candidates.append(list(candidate_tuple))
        
        return unique_candidates
    
    def max_match_cut(self, sentence: str) -> List[str]:
        """最大匹配法分词
        
        Args:
            sentence: 输入文本
        
        Returns:
            分词结果
        """
        result = []
        max_len = 5  # 最大词长
        i = 0
        n = len(sentence)
        
        while i < n:
            matched = False
            for j in range(min(i + max_len, n), i, -1):
                word = sentence[i:j]
                if word in self.dictionary:
                    result.append(word)
                    i = j
                    matched = True
                    break
            if not matched:
                result.append(sentence[i])
                i += 1
        
        return result
    
    def kg_based_cut(self, sentence: str, kg_entities: List[Dict[str, Any]]) -> List[str]:
        """基于知识图谱实体的分词
        
        Args:
            sentence: 输入文本
            kg_entities: 知识图谱实体列表
        
        Returns:
            分词结果
        """
        result = []
        i = 0
        n = len(sentence)
        
        # 提取所有知识图谱实体
        kg_words = [entity['entity'] for entity in kg_entities]
        kg_words.sort(key=len, reverse=True)  # 按长度降序排列
        
        while i < n:
            matched = False
            for word in kg_words:
                word_len = len(word)
                if i + word_len <= n and sentence[i:i+word_len] == word:
                    result.append(word)
                    i += word_len
                    matched = True
                    break
            if not matched:
                result.append(sentence[i])
                i += 1
        
        return result
    
    def multimodal_based_cut(self, sentence: str, multimodal_features: Dict[str, Any]) -> List[str]:
        """基于多模态特征的分词
        
        Args:
            sentence: 输入文本
            multimodal_features: 多模态特征
        
        Returns:
            分词结果
        """
        # 简单的实现，基于文本特征的相似度
        # 实际实现中可以使用多模态特征进行更复杂的决策
        return self.max_match_cut(sentence)
    
    def calculate_reward(self, sentence: str, candidate: List[str], kg_entities: List[Dict[str, Any]], multimodal_features: Dict[str, Any]) -> float:
        """计算奖励函数
        
        Args:
            sentence: 输入文本
            candidate: 候选分词结果
            kg_entities: 知识图谱实体列表
            multimodal_features: 多模态特征
        
        Returns:
            奖励值
        """
        reward = 0.0
        
        # 1. 词典匹配度奖励
        dict_match_reward = self._calculate_dict_match_reward(candidate)
        reward += 0.4 * dict_match_reward
        
        # 2. 知识图谱实体链接概率奖励
        kg_link_reward = self._calculate_kg_link_reward(candidate, kg_entities)
        reward += 0.3 * kg_link_reward
        
        # 3. 跨模态特征相似度奖励
        multimodal_reward = self._calculate_multimodal_reward(candidate, multimodal_features)
        reward += 0.3 * multimodal_reward
        
        return reward
    
    def _calculate_dict_match_reward(self, candidate: List[str]) -> float:
        """计算词典匹配度奖励
        
        Args:
            candidate: 候选分词结果
        
        Returns:
            词典匹配度奖励
        """
        match_count = 0
        total_words = len(candidate)
        
        for word in candidate:
            if word in self.dictionary:
                match_count += 1
        
        return match_count / total_words if total_words > 0 else 0.0
    
    def _calculate_kg_link_reward(self, candidate: List[str], kg_entities: List[Dict[str, Any]]) -> float:
        """计算知识图谱实体链接概率奖励
        
        Args:
            candidate: 候选分词结果
            kg_entities: 知识图谱实体列表
        
        Returns:
            知识图谱实体链接概率奖励
        """
        kg_words = set([entity['entity'] for entity in kg_entities])
        link_count = 0
        
        for word in candidate:
            if word in kg_words:
                link_count += 1
        
        return link_count / len(candidate) if len(candidate) > 0 else 0.0
    
    def _calculate_multimodal_reward(self, candidate: List[str], multimodal_features: Dict[str, Any]) -> float:
        """计算跨模态特征相似度奖励
        
        Args:
            candidate: 候选分词结果
            multimodal_features: 多模态特征
        
        Returns:
            跨模态特征相似度奖励
        """
        # 简单的实现，返回固定值
        # 实际实现中需要计算多模态特征与分词结果的相似度
        return 0.5
    
    def update_dict(self, word: str, freq: int = 1, tag: str = None):
        """更新词典
        
        Args:
            word: 新词语
            freq: 词频
            tag: 词性
        """
        self.dictionary[word] += freq
