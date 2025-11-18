# jieba 中文分词增强模块使用指南

## 概述

jieba 中文分词现已支持三大增强功能模块，提供更丰富的分词能力和应用场景：

1. **多模态分词**：支持文本、图像(OCR)、语音(ASR)、代码等不同模态的文本输入
2. **因果推断歧义消解**：基于因果关系图谱解决分词歧义问题
3. **低资源语言迁移学习**：支持跨语言知识蒸馏和低资源语言分词

## 安装

确保使用最新版本的 jieba：

```bash
pip install jieba --upgrade
```

## 一、多模态分词

### 功能说明

MultimodalTokenizer 支持多种模态的文本输入，包括：
- 普通文本 (text)
- 图像识别文本 (ocr)
- 语音识别文本 (asr)
- 代码文本 (code)

根据不同模态的特点，自动调整分词策略。

### 使用示例

```python
import jieba
from jieba.multimodal import MultimodalTokenizer

# 初始化多模态分词器
mm_tokenizer = MultimodalTokenizer(jieba.Tokenizer())

# 普通文本分词
text = "这是一段普通文本"
result = mm_tokenizer.lcut(text, modality='text')
print("普通文本分词结果:", '/'.join(result))

# OCR文本分词
ocr_text = "OCR识别结果 2023年12月1日"
result = mm_tokenizer.lcut(ocr_text, modality='ocr')
print("OCR文本分词结果:", '/'.join(result))

# ASR文本分词
asr_text = "语音识别结果可能包含一些语气词"
result = mm_tokenizer.lcut(asr_text, modality='asr')
print("ASR文本分词结果:", '/'.join(result))

# 代码文本分词
code_text = "def function(x): return x + 1"
result = mm_tokenizer.lcut(code_text, modality='code')
print("代码文本分词结果:", '/'.join(result))
```

### 参数说明

- `base_tokenizer`: 基础分词器实例，如 `jieba.Tokenizer()`
- `modality`: 输入文本模态类型，可选值为 'text', 'ocr', 'asr', 'code'

## 二、因果推断歧义消解

### 功能说明

CausalDisambiguation 基于因果关系图谱解决分词歧义问题，能够：
- 识别文本中的因果关系标记词
- 构建因果关系图谱
- 基于因果关系消解分词歧义

### 使用示例

```python
import jieba
from jieba.causal_disambiguation import CausalDisambiguation

# 初始化因果歧义消解分词器
causal_tokenizer = CausalDisambiguation(jieba.Tokenizer())

# 测试存在歧义的句子
ambiguous_sent = "结婚的和尚未结婚的"
result = causal_tokenizer.lcut(ambiguous_sent)
print("歧义句子分词结果:", '/'.join(result))

# 测试包含因果关系的句子
causal_sent = "因为下雨所以地面湿了"
result = causal_tokenizer.lcut(causal_sent)
print("因果关系句子分词结果:", '/'.join(result))

# 测试另一个歧义句子
another_ambiguous_sent = "和尚未完成任务"
result = causal_tokenizer.lcut(another_ambiguous_sent)
print("另一个歧义句子分词结果:", '/'.join(result))
```

### 参数说明

- `base_tokenizer`: 基础分词器实例，如 `jieba.Tokenizer()`

## 三、低资源语言迁移学习

### 功能说明

LowResourceLanguageTokenizer 支持低资源语言分词，目前支持：
- 藏语 (tibetan)
- 维吾尔语 (uyghur)

支持跨语言知识蒸馏，从中文分词器迁移知识到低资源语言分词器。

### 使用示例

```python
import jieba
from jieba.low_resource import LowResourceLanguageTokenizer

# 初始化低资源语言分词器
tibetan_tokenizer = LowResourceLanguageTokenizer(jieba.Tokenizer(), language='tibetan')
uyghur_tokenizer = LowResourceLanguageTokenizer(jieba.Tokenizer(), language='uyghur')

# 测试藏语分词
tibetan_text = "བོད་སྐད་ལ་སྐད་བཅོས་"
result = tibetan_tokenizer.lcut(tibetan_text)
print("藏语分词结果:", '/'.join(result))

# 测试维吾尔语分词
uyghur_text = "ئۇيغۇرچە تىلنى پارتا"
result = uyghur_tokenizer.lcut(uyghur_text)
print("维吾尔语分词结果:", '/'.join(result))
```

### 参数说明

- `base_tokenizer`: 基础中文分词器实例，如 `jieba.Tokenizer()`
- `language`: 目标低资源语言，可选值为 'tibetan', 'uyghur'
- `distill_model_path`: 蒸馏模型路径（可选）

### 知识蒸馏

```python
# 创建平行语料库
parallel_corpus = [
    ("你好世界", "བདེ་ལེགས་འཛམ་གླིང་"),
    ("我爱中文", "བོད་སྐད་ལ་དགའ་དུང་"),
    # ... 更多平行语料
]

# 蒸馏知识
tibetan_tokenizer.distill_knowledge(parallel_corpus)

# 保存模型
tibetan_tokenizer.save_model("tibetan_distill_model.pkl")

# 加载模型
new_tokenizer = LowResourceLanguageTokenizer(jieba.Tokenizer(), language='tibetan', distill_model_path="tibetan_distill_model.pkl")
```

## 全局接口

为了方便使用，三大增强模块也提供了全局接口：

```python
import jieba

# 多模态分词接口
result = jieba.multimodal_tokenizer("OCR识别文本", modality='ocr')

# 因果歧义消解接口
result = jieba.causal_tokenizer("结婚的和尚未结婚的")

# 低资源语言分词接口
result = jieba.low_resource_tokenizer("བོད་སྐད་", language='tibetan')

# 或者使用列表形式
result_list = jieba.lcut_for_multimodal("OCR识别文本", modality='ocr')
result_list = jieba.lcut_for_causal("结婚的和尚未结婚的")
result_list = jieba.lcut_for_low_resource("བོད་སྐད་", language='tibetan')
```

## 技术架构

### 1. 多模态分词架构

```
┌─────────────────────────────────────────────────┐
│                MultimodalTokenizer              │
├─────────────────┬───────────────────────────────┤
│  模态检测模块   │  文本预处理模块              │
├─────────────────┼───────────────────────────────┤
│  分词策略调整   │  分词结果后处理              │
└─────────────────┴───────────────────────────────┘
```

### 2. 因果推断歧义消解架构

```
┌─────────────────────────────────────────────────┐
│           CausalDisambiguation                  │
├─────────────────┬───────────────────────────────┤
│  因果标记识别   │  因果图谱构建                │
├─────────────────┼───────────────────────────────┤
│  歧义消解算法   │  分词结果后处理              │
└─────────────────┴───────────────────────────────┘
```

### 3. 低资源语言迁移学习架构

```
┌─────────────────────────────────────────────────┐
│        LowResourceLanguageTokenizer             │
├─────────────────┬───────────────────────────────┤
│  语言特征加载   │  跨语言知识蒸馏              │
├─────────────────┼───────────────────────────────┤
│  分词逻辑       │  模型保存/加载              │
└─────────────────┴───────────────────────────────┘
```

## 版本兼容性

- Python 2.7
- Python 3.4+

## 性能优化

- 所有模块均支持多线程处理
- 知识蒸馏支持增量训练
- 因果图谱构建采用优化算法

## 未来改进

1. 支持更多模态类型
2. 扩展更多低资源语言
3. 优化因果关系识别算法
4. 支持自定义模态处理策略
5. 提供预训练模型下载

## 联系方式

如果您有任何问题或建议，请通过以下方式联系我们：
- GitHub: https://github.com/fxsjy/jieba
- 邮件: fxsjy@gmail.com

---

jieba 中文分词 - 让中文分词更智能！
