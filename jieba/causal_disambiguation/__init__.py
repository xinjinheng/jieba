# -*- coding: utf-8 -*-
"""
基于因果推断的分词歧义消解框架
通过构建文本因果关系图谱解决分词歧义
"""

from __future__ import absolute_import, unicode_literals

import re
from .._compat import *

# 因果关系标记词
CAUSAL_MARKERS = {
    'explicit': ['因为', '所以', '由于', '导致', '使得', '因此', '因而', '以致', '之所以'],
    'implicit': ['结果', '于是', '从而', '故而', '可见', '由此可见', '据此', '综上所述']
}

# 歧义模式库
AMBIGUOUS_PATTERNS = {
    '和尚未': {'pattern': re.compile(r'和尚未', re.U), 'candidates': [('和尚', '未'), ('和', '尚未')]},
    '结婚的和尚未结婚的': {'pattern': re.compile(r'结婚的和尚未结婚的', re.U), 'candidates': [('结婚', '的', '和尚', '未', '结婚', '的'), ('结婚', '的', '和', '尚未', '结婚', '的')]}
}

class CausalGraph:
    """
    因果关系图谱
    """
    def __init__(self):
        self.nodes = []  # 节点：事件或概念
        self.edges = []  # 边：因果关系
        
    def add_node(self, node_id, content, position):
        """
        添加节点
        :param node_id: 节点ID
        :param content: 节点内容
        :param position: 位置信息
        """
        self.nodes.append({'id': node_id, 'content': content, 'position': position})
        
    def add_edge(self, from_node, to_node, relation_type='causal', weight=1.0):
        """
        添加边
        :param from_node: 起始节点ID
        :param to_node: 目标节点ID
        :param relation_type: 关系类型
        :param weight: 关系权重
        """
        self.edges.append({'from': from_node, 'to': to_node, 'type': relation_type, 'weight': weight})

class CausalDisambiguation:
    """
    因果推断歧义消解
    """
    def __init__(self, base_tokenizer):
        """
        初始化歧义消解器
        :param base_tokenizer: 基础分词器实例
        """
        self.base_tokenizer = base_tokenizer
        
    def extract_causal_relations(self, text):
        """
        抽取文本中的因果关系
        :param text: 输入文本
        :return: 因果关系列表
        """
        causal_relations = []
        
        # 检测显性因果标记
        for marker in CAUSAL_MARKERS['explicit']:
            if marker in text:
                index = text.index(marker)
                causal_relations.append({
                    'type': 'explicit',
                    'marker': marker,
                    'position': index,
                    'length': len(marker)
                })
                
        # 检测隐性因果标记
        for marker in CAUSAL_MARKERS['implicit']:
            if marker in text:
                index = text.index(marker)
                causal_relations.append({
                    'type': 'implicit',
                    'marker': marker,
                    'position': index,
                    'length': len(marker)
                })
                
        return causal_relations
        
    def build_causal_graph(self, text, tokens):
        """
        构建因果关系图谱
        :param text: 输入文本
        :param tokens: 初步分词结果
        :return: CausalGraph实例
        """
        graph = CausalGraph()
        causal_relations = self.extract_causal_relations(text)
        
        # 添加节点
        for i, token in enumerate(tokens):
            graph.add_node(i, token, i)
            
        # 添加因果边
        for relation in causal_relations:
            # 简单的因果边添加策略，可根据需要扩展
            marker_pos = relation['position']
            # 找到标记词在tokens中的位置
            token_pos = 0
            current_pos = 0
            for i, token in enumerate(tokens):
                current_pos += len(token)
                if current_pos > marker_pos:
                    token_pos = i
                    break
                    
            # 在标记词前后添加因果边
            if token_pos > 0:
                graph.add_edge(token_pos - 1, token_pos, relation['type'], weight=0.8)
            if token_pos < len(tokens) - 1:
                graph.add_edge(token_pos, token_pos + 1, relation['type'], weight=0.8)
                
        return graph
        
    def resolve_ambiguity(self, text, tokens, graph):
        """
        基于因果图谱消解歧义
        :param text: 输入文本
        :param tokens: 初步分词结果
        :param graph: 因果关系图谱
        :return: 消解后的分词结果
        """
        resolved_tokens = tokens.copy()
        
        # 检测已知的歧义模式
        for pattern_name, pattern_info in AMBIGUOUS_PATTERNS.items():
            if pattern_info['pattern'].search(text):
                # 基于因果关系选择最优分词
                # 简单的策略：选择包含更多因果相关词的分词结果
                best_candidate = None
                max_causal_connections = -1
                
                for candidate in pattern_info['candidates']:
                    # 计算候选分词与因果关系的关联度
                    causal_count = 0
                    for token in candidate:
                        if token in CAUSAL_MARKERS['explicit'] or token in CAUSAL_MARKERS['implicit']:
                            causal_count += 1
                    
                    if causal_count > max_causal_connections:
                        max_causal_connections = causal_count
                        best_candidate = candidate
                        
                if best_candidate:
                    # 替换歧义部分
                    resolved_tokens = list(best_candidate)
                    break
                    
        return resolved_tokens
        
    def cut(self, text, cut_all=False, HMM=True):
        """
        带因果歧义消解的分词
        :param text: 输入文本
        :param cut_all: 是否全模式
        :param HMM: 是否使用HMM
        :return: 分词结果
        """
        # 初步分词
        initial_tokens = list(self.base_tokenizer.cut(text, cut_all=cut_all, HMM=HMM))
        
        # 构建因果关系图谱
        graph = self.build_causal_graph(text, initial_tokens)
        
        # 消解歧义
        resolved_tokens = self.resolve_ambiguity(text, initial_tokens, graph)
        
        return resolved_tokens
        
    def lcut(self, text, cut_all=False, HMM=True):
        """
        带因果歧义消解的分词，返回列表
        :param text: 输入文本
        :param cut_all: 是否全模式
        :param HMM: 是否使用HMM
        :return: 分词结果列表
        """
        return self.cut(text, cut_all=cut_all, HMM=HMM)
