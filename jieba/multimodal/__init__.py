# -*- coding: utf-8 -*-
"""
多模态分词增强模块
支持图片OCR文本、语音转写文本、代码混合文本的跨模态分词
"""

from __future__ import absolute_import, unicode_literals

import re
from .._compat import *

# 模态类型定义
MODALITY_TYPE = {
    'TEXT': 'text',             # 纯文本
    'OCR': 'ocr',               # OCR识别文本
    'ASR': 'asr',               # 语音转写文本
    'CODE': 'code',             # 代码文本
    'MIXED': 'mixed'            # 混合模态
}

# 模态边界检测正则表达式
# OCR文本特征：可能包含识别错误、特殊符号
RE_OCR_PATTERN = re.compile(r'([\u4E00-\u9FD5a-zA-Z0-9]+[\?\!\@\#\$\%\^\&\*\(\)\_\-\+\=\[\]\{\}\|\;\:\'"\<\>\,\.\/\?]*)(?=\s|$)', re.U)

# ASR文本特征：包含语气词、停顿标记
RE_ASR_PATTERN = re.compile(r'([\u4E00-\u9FD5a-zA-Z0-9]+(?:嗯|啊|哦|呢|吧|嘛|哟|呵)*)(?=\s|$)', re.U)

# 代码文本特征：包含编程语言关键字、符号
RE_CODE_PATTERN = re.compile(r'([a-zA-Z0-9_]+|\{|\}|\(|\)|\[|\]|\;|\:|\=|\+|\-|\*|\/|\!|\@|\#|\$|\%|\^|\&|\*|\~|\`|\<|\>|\,|\.|\?|\|\/)(?=\s|$)', re.U)

class MultimodalTokenizer(object):
    """
    多模态分词器
    """
    def __init__(self, base_tokenizer):
        """
        初始化多模态分词器
        :param base_tokenizer: 基础分词器实例
        """
        self.base_tokenizer = base_tokenizer
        
    def detect_modality(self, text):
        """
        检测文本模态类型
        :param text: 输入文本
        :return: 模态类型
        """
        # 简单的模态检测规则，可以根据需要扩展
        if re.search(r'(\{|\}|\(|\)|\[|\]|\;|\:|\=)', text):
            return MODALITY_TYPE['CODE']
        elif re.search(r'(嗯|啊|哦|呢|吧|嘛|哟|呵)', text):
            return MODALITY_TYPE['ASR']
        elif re.search(r'(\?\!\@\#\$\%\^\&\*\(\)\_\-\+\=\[\]\{\}\|\;\:\'"\<\>\,\.\/\?){2,}', text):
            return MODALITY_TYPE['OCR']
        else:
            return MODALITY_TYPE['TEXT']
            
    def preprocess(self, text, modality):
        """
        根据模态类型预处理文本
        :param text: 输入文本
        :param modality: 模态类型
        :return: 预处理后的文本
        """
        if modality == MODALITY_TYPE['OCR']:
            # OCR文本去噪：去除连续的特殊符号
            text = re.sub(r'([\?\!\@\#\$\%\^\&\*\(\)\_\-\+\=\[\]\{\}\|\;\:\'"\<\>\,\.\/\?]){2,}', r'\1', text)
        elif modality == MODALITY_TYPE['ASR']:
            # ASR文本处理：保留语气词作为单独 token
            pass
        elif modality == MODALITY_TYPE['CODE']:
            # 代码文本处理：保留编程语言结构
            pass
        return text
        
    def adjust_segmentation_strategy(self, modality):
        """
        根据模态类型调整分词策略
        :param modality: 模态类型
        :return: 分词策略参数 (cut_all, HMM)
        """
        if modality == MODALITY_TYPE['OCR']:
            # OCR文本：关闭HMM，提高容错性
            return False, False
        elif modality == MODALITY_TYPE['ASR']:
            # ASR文本：开启HMM，识别口语化表达
            return False, True
        elif modality == MODALITY_TYPE['CODE']:
            # 代码文本：精确模式，关闭HMM
            return False, False
        else:
            # 默认文本：使用默认策略
            return False, True
            
    def cut(self, text, cut_all=False, HMM=True, modality=None):
        """
        多模态分词
        :param text: 输入文本
        :param cut_all: 是否全模式
        :param HMM: 是否使用HMM
        :param modality: 指定模态类型（可选，自动检测默认）
        :return: 分词结果
        """
        if not modality:
            modality = self.detect_modality(text)
            
        # 预处理文本
        processed_text = self.preprocess(text, modality)
        
        # 调整分词策略
        if not cut_all or not HMM:
            # 如果用户指定了策略，则使用用户指定的
            cut_all, HMM = cut_all, HMM
        else:
            # 否则根据模态调整
            cut_all, HMM = self.adjust_segmentation_strategy(modality)
            
        # 使用基础分词器分词
        return self.base_tokenizer.cut(processed_text, cut_all=cut_all, HMM=HMM)
        
    def lcut(self, text, cut_all=False, HMM=True, modality=None):
        """
        多模态分词，返回列表
        :param text: 输入文本
        :param cut_all: 是否全模式
        :param HMM: 是否使用HMM
        :param modality: 指定模态类型（可选，自动检测默认）
        :return: 分词结果列表
        """
        return list(self.cut(text, cut_all=cut_all, HMM=HMM, modality=modality))
