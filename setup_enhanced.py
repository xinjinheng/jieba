# 增强型jieba分词系统安装配置

from setuptools import setup, find_packages
import os

# 读取README文件
with open(os.path.join(os.path.dirname(__file__), 'README.md'), 'r', encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='enhanced-jieba',
    version='1.0.0',
    description='Enhanced jieba tokenizer with multimodal knowledge augmentation and causal reasoning',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Your Name',
    author_email='your.email@example.com',
    url='https://github.com/yourusername/enhanced-jieba',
    packages=find_packages(include=['enhanced_jieba', 'enhanced_jieba.*']),
    install_requires=[
        'jieba>=0.42.1',
        'numpy>=1.19.0',
        'sentence-transformers>=2.2.0',
        'nltk>=3.6.0',
        'torch>=1.9.0',
        'transformers>=4.12.0'
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.6',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Topic :: Text Processing :: Linguistic',
        'Topic :: Artificial Intelligence',
        'Topic :: Natural Language Processing'
    ],
    keywords='jieba tokenizer nlp natural-language-processing multimodal knowledge-graph causal-reasoning',
    python_requires='>=3.6',
    include_package_data=True,
    zip_safe=False
)
