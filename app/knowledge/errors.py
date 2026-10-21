class KnowledgeUnavailable(Exception):
    """嵌入服务或向量库暂时不可用，属于可重试的只读查询失败。"""


class DocumentError(ValueError):
    """知识文档格式不符合约定。"""
